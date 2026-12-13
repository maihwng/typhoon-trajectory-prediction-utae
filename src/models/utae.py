"""U-TAE v2.0: Spatiotemporal Typhoon Trajectory Prediction (ERA5 + IBTrACS).

Combines a 2D Convolutional Spatial Encoder, a Lightweight Temporal Attention
Encoder (LTAE2d) with storm-centered spatial attention pooling over 21-channel
ERA5 + storm-mask grids, and a GRU past-track kinematic encoder to predict
6-step (+6h to +36h) typhoon center coordinates and auxiliary spatial heatmaps.

Strict temporal & storm-grouped evaluation protocol (zero data leakage):
- Train: 2021-2023 (80% of storms, grouped by Storm ID)
- Validation: 2021-2023 (20% of disjoint storms, used for checkpoint selection)
- Test: 2024 (100% held-out unseen season, 11 South China Sea typhoons)
"""

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr
from torch.utils.data import DataLoader, TensorDataset

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ======================================================
# CONFIG
# ======================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = Path(os.getenv("IBTRACS_RAW_CSV", PROJECT_ROOT / "data" / "raw" / "ibtracs.WP.list.v04r01.csv"))
ERA5_DIR = Path(os.getenv("ERA5_DIR", PROJECT_ROOT / "data" / "raw" / "ERA5_Data"))
CHECKPOINT_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "utae_era5_ibtracs.pt"))
TEST_PRED_CSV = PROJECT_ROOT / "data" / "sample" / "test_2024_predictions.csv"
TRAIN_LOG_CSV = PROJECT_ROOT / "results" / "logs" / "utae_v2_training.csv"
METRICS_JSON = PROJECT_ROOT / "results" / "logs" / "utae_v2_metrics.json"
MODEL_VERSION = "utae_era5_ibtracs_v2.0"

LON_MIN, LON_MAX = 100.0, 125.0
LAT_MIN, LAT_MAX = 0.0, 25.0
YEARS = range(2021, 2025)
MONTH_MIN, MONTH_MAX = 6, 12

IMG_SIZE = 64
T_INPUT = 5
HORIZON = 6
HEATMAP_SIGMA = 2.0

SURFACE_VARS = ["msl", "sst", "u10", "v10", "tcwv"]
PRESSURE_VARS = ["r", "vo", "u", "v", "z"]
PRESSURE_LEVELS = [850.0, 500.0, 200.0]
ERA5_CHANNELS = len(SURFACE_VARS) + len(PRESSURE_VARS) * len(PRESSURE_LEVELS)  # 20
INPUT_CHANNELS = ERA5_CHANNELS + 1  # 20 ERA5 channels + 1 past storm-center Gaussian mask
TRACK_FEATURES = 6  # [lat_norm, lon_norm, dlat, dlon, ddlat, ddlon]


# ======================================================
# GEO / HEATMAP UTILS
# ======================================================
def coord_to_pixel(lat, lon, size=IMG_SIZE):
    x = (lon - LON_MIN) / (LON_MAX - LON_MIN) * (size - 1)
    y = (LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * (size - 1)
    return x, y


def pixel_to_coord(x, y, size=IMG_SIZE):
    lon = LON_MIN + x / (size - 1) * (LON_MAX - LON_MIN)
    lat = LAT_MAX - y / (size - 1) * (LAT_MAX - LAT_MIN)
    return lat, lon


def gaussian_heatmap(lat, lon, size=IMG_SIZE, sigma=HEATMAP_SIGMA):
    cx, cy = coord_to_pixel(lat, lon, size)
    yy, xx = np.mgrid[0:size, 0:size]
    heatmap = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return heatmap.astype(np.float32)


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2.0 * radius * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def haversine_km_np(lat1, lon1, lat2, lon2):
    radius = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.clip(np.sqrt(np.clip(a, 0.0, 1.0)), 0.0, 1.0))


def haversine_loss_torch(pred_coords, true_coords):
    """Differentiable spherical Haversine distance loss (km)."""
    lat1 = torch.deg2rad(pred_coords[..., 0])
    lon1 = torch.deg2rad(pred_coords[..., 1])
    lat2 = torch.deg2rad(true_coords[..., 0])
    lon2 = torch.deg2rad(true_coords[..., 1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = torch.sin(dlat / 2.0) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2.0) ** 2
    km = 2.0 * 6371.0 * torch.asin(torch.sqrt(torch.clamp(a, min=1e-12, max=1.0 - 1e-7)))
    return km.mean()


# ======================================================
# DATA LOADING & PREPROCESSING
# ======================================================
def load_ibtracs_tracks(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path, skiprows=[1], low_memory=False)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    for col in ["LAT", "LON", "USA_WIND"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        df["ISO_TIME"].dt.year.isin(YEARS)
        & df["ISO_TIME"].dt.month.between(MONTH_MIN, MONTH_MAX)
        & df["ISO_TIME"].dt.hour.isin([0, 6, 12, 18])
        & df["LAT"].between(LAT_MIN, LAT_MAX)
        & df["LON"].between(LON_MIN, LON_MAX)
        & (df["NATURE"] != "ET")
    ].copy()

    df = df.dropna(subset=["SID", "ISO_TIME", "LAT", "LON"])
    df = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)
    return df


def make_track_samples(df, t_input=T_INPUT, horizon=HORIZON):
    samples = []
    needed = t_input + horizon
    for sid, group in df.groupby("SID"):
        group = group.sort_values("ISO_TIME").reset_index(drop=True)
        for start in range(len(group) - needed + 1):
            window = group.iloc[start : start + needed]
            dt_hours = window["ISO_TIME"].diff().dropna().dt.total_seconds() / 3600.0
            if not (dt_hours == 6).all():
                continue
            samples.append(
                {
                    "sid": str(sid),
                    "name": str(window["NAME"].iloc[0]),
                    "year": int(window["ISO_TIME"].iloc[0].year),
                    "input_times": window["ISO_TIME"].iloc[:t_input].tolist(),
                    "target_times": window["ISO_TIME"].iloc[t_input:].tolist(),
                    "input_lats": window["LAT"].iloc[:t_input].to_numpy(np.float32),
                    "input_lons": window["LON"].iloc[:t_input].to_numpy(np.float32),
                    "target_lats": window["LAT"].iloc[t_input:].to_numpy(np.float32),
                    "target_lons": window["LON"].iloc[t_input:].to_numpy(np.float32),
                }
            )
    return samples


def _open_era5_dataset(nc_path):
    """Open NetCDF using h5netcdf (safe on Windows Unicode paths) with netcdf4 fallback."""
    try:
        return xr.open_dataset(nc_path, engine="h5netcdf")
    except Exception:
        return xr.open_dataset(nc_path, engine="netcdf4")


def build_spatiotemporal_tensors(samples, era5_dir=ERA5_DIR):
    """Build cached float32 tensors for fast training/evaluation."""
    era5_dir = Path(era5_dir)
    needed_times = sorted({t for s in samples for t in s["input_times"]})
    times_by_year = {}
    for t in needed_times:
        times_by_year.setdefault(t.year, []).append(t)

    frame_cache = {}
    for year, ytimes in sorted(times_by_year.items()):
        sf_path = era5_dir / f"surface_{year}.nc"
        pf_path = era5_dir / f"pressure_{year}.nc"
        if not sf_path.exists() or not pf_path.exists():
            raise FileNotFoundError(
                f"Missing ERA5 files for {year}: expected {sf_path} and {pf_path}."
            )
        with _open_era5_dataset(sf_path) as sds, _open_era5_dataset(pf_path) as pds:
            ts_arr = np.array([np.datetime64(pd.Timestamp(t)) for t in ytimes])
            s_sub = sds[SURFACE_VARS].sel(valid_time=ts_arr, method="nearest").load()
            p_sub = (
                pds[PRESSURE_VARS]
                .sel(valid_time=ts_arr, method="nearest")
                .sel(pressure_level=PRESSURE_LEVELS, method="nearest")
                .load()
            )
            for idx, t in enumerate(ytimes):
                chans = []
                for var in SURFACE_VARS:
                    arr = np.nan_to_num(s_sub[var].values[idx].astype(np.float32), nan=0.0)
                    ten = F.interpolate(
                        torch.from_numpy(arr)[None, None],
                        size=(IMG_SIZE, IMG_SIZE),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0].numpy()
                    std = ten.std()
                    chans.append((ten - ten.mean()) / std if std > 1e-6 else ten * 0.0)
                for l_idx in range(len(PRESSURE_LEVELS)):
                    for var in PRESSURE_VARS:
                        arr = np.nan_to_num(p_sub[var].values[idx, l_idx].astype(np.float32), nan=0.0)
                        ten = F.interpolate(
                            torch.from_numpy(arr)[None, None],
                            size=(IMG_SIZE, IMG_SIZE),
                            mode="bilinear",
                            align_corners=False,
                        )[0, 0].numpy()
                        std = ten.std()
                        chans.append((ten - ten.mean()) / std if std > 1e-6 else ten * 0.0)
                frame_cache[t] = np.stack(chans, axis=0)

    x_era5_list, x_track_list, y_coords_list, y_hm_list = [], [], [], []
    for s in samples:
        frames = []
        for idx, t in enumerate(s["input_times"]):
            hm_in = gaussian_heatmap(s["input_lats"][idx], s["input_lons"][idx])[None]
            frames.append(np.concatenate([frame_cache[t], hm_in], axis=0))
        x_era5_list.append(np.stack(frames, axis=0))

        lats, lons = s["input_lats"], s["input_lons"]
        dlat = np.zeros_like(lats)
        dlon = np.zeros_like(lons)
        dlat[1:] = lats[1:] - lats[:-1]
        dlon[1:] = lons[1:] - lons[:-1]
        dlat[0], dlon[0] = dlat[1], dlon[1]
        ddlat = np.zeros_like(lats)
        ddlon = np.zeros_like(lons)
        ddlat[1:] = dlat[1:] - dlat[:-1]
        ddlon[1:] = dlon[1:] - dlon[:-1]
        lat_n = (lats - LAT_MIN) / (LAT_MAX - LAT_MIN)
        lon_n = (lons - LON_MIN) / (LON_MAX - LON_MIN)
        x_track_list.append(np.stack([lat_n, lon_n, dlat, dlon, ddlat, ddlon], axis=-1))

        y_coords_list.append(np.stack([s["target_lats"], s["target_lons"]], axis=-1))
        y_hm_list.append(
            np.stack(
                [gaussian_heatmap(la, lo) for la, lo in zip(s["target_lats"], s["target_lons"])],
                axis=0,
            )
        )

    return (
        np.stack(x_era5_list).astype(np.float32),
        np.stack(x_track_list).astype(np.float32),
        np.stack(y_coords_list).astype(np.float32),
        np.stack(y_hm_list).astype(np.float32),
    )


def split_samples_strict(samples, val_storm_ratio=0.2, test_year=2024, seed=42):
    """Storm-grouped Train/Val on years < test_year; strict held-out Test on test_year."""
    sids_pre = sorted({s["sid"] for s in samples if s["year"] < test_year})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sids_pre))
    n_val_storms = max(1, int(round(len(sids_pre) * val_storm_ratio)))
    val_sids = {sids_pre[i] for i in perm[:n_val_storms]}

    train_idx = [i for i, s in enumerate(samples) if s["year"] < test_year and s["sid"] not in val_sids]
    val_idx = [i for i, s in enumerate(samples) if s["year"] < test_year and s["sid"] in val_sids]
    test_idx = [i for i, s in enumerate(samples) if s["year"] == test_year]
    return train_idx, val_idx, test_idx


def persistence_predict_coords(sample, horizon=HORIZON):
    """Kinematic linear-extrapolation baseline using last 6h velocity."""
    v_lat = float(sample["input_lats"][-1] - sample["input_lats"][-2])
    v_lon = float(sample["input_lons"][-1] - sample["input_lons"][-2])
    last_lat = float(sample["input_lats"][-1])
    last_lon = float(sample["input_lons"][-1])
    coords = np.zeros((horizon, 2), dtype=np.float32)
    for k in range(1, horizon + 1):
        coords[k - 1, 0] = last_lat + k * v_lat
        coords[k - 1, 1] = last_lon + k * v_lon
    return coords


# ======================================================
# MODEL: ERA5 + PAST TRACK -> UTAE/LTAE -> TRAJECTORY + HEATMAP
# ======================================================
class LTAE2d(nn.Module):
    def __init__(self, channels=48, num_heads=4, dropout=0.15):
        super().__init__()
        self.attn = nn.MultiheadAttention(channels, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        seq = x.permute(0, 3, 4, 1, 2).contiguous().view(b * h * w, t, c)
        out, _ = self.attn(seq, seq, seq)
        out = self.norm(out + seq)
        out = out.mean(dim=1)
        return out.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()


class UTAE(nn.Module):
    """U-TAE v2.0 with storm-centered spatial attention and kinematic residual fusion."""

    def __init__(self, in_channels=INPUT_CHANNELS, hidden=48, horizon=HORIZON, track_features=TRACK_FEATURES):
        super().__init__()
        self.horizon = horizon
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        )
        self.ltae = LTAE2d(hidden, num_heads=4, dropout=0.15)

        self.heatmap_head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(hidden, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, horizon, 1),
        )

        self.track_enc = nn.GRU(input_size=track_features, hidden_size=48, num_layers=1, batch_first=True)

        self.traj_head = nn.Sequential(
            nn.Linear(hidden * 2 + 48, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, horizon * 2),
        )
        nn.init.zeros_(self.traj_head[-1].weight)
        nn.init.zeros_(self.traj_head[-1].bias)

    def forward(self, x_era5, x_track):
        # x_era5: (B, T, 21, 64, 64), x_track: (B, T, 6)
        b, t = x_era5.shape[:2]
        feats = [self.enc2(self.enc1(x_era5[:, i])) for i in range(t)]
        feats = torch.stack(feats, dim=1)  # (B, T, hidden, 16, 16)
        temporal = self.ltae(feats)        # (B, hidden, 16, 16)
        hm_logits = self.heatmap_head(temporal)

        # Storm-centered spatial attention pooling using the last past storm-mask channel
        last_mask = F.interpolate(x_era5[:, -1, ERA5_CHANNELS : ERA5_CHANNELS + 1], size=(16, 16), mode="bilinear", align_corners=False)
        mask_weights = last_mask / (last_mask.sum(dim=(2, 3), keepdim=True) + 1e-6)
        local_vec = (temporal * mask_weights).sum(dim=(2, 3))
        global_vec = temporal.mean(dim=(2, 3))

        _, h_trk = self.track_enc(x_track)
        track_vec = h_trk.squeeze(0)

        delta_corr = self.traj_head(torch.cat([local_vec, global_vec, track_vec], dim=-1)).view(b, self.horizon, 2)

        # Smooth kinematic prior + learned atmospheric steering correction
        last_lat = x_track[:, -1, 0] * (LAT_MAX - LAT_MIN) + LAT_MIN
        last_lon = x_track[:, -1, 1] * (LON_MAX - LON_MIN) + LON_MIN
        v_lat = 0.65 * x_track[:, -1, 2] + 0.35 * x_track[:, -2, 2]
        v_lon = 0.65 * x_track[:, -1, 3] + 0.35 * x_track[:, -2, 3]
        steps = torch.arange(1, self.horizon + 1, device=x_track.device, dtype=x_track.dtype)[None, :, None]
        base_pos = torch.stack([last_lat, last_lon], dim=-1)[:, None, :]
        base_vel = torch.stack([v_lat, v_lon], dim=-1)[:, None, :]
        pred_coords = base_pos + steps * base_vel + delta_corr
        return pred_coords, hm_logits


class HeatmapLoss(nn.Module):
    def __init__(self, pos_weight=20.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(pos_weight))

    def forward(self, logits, target):
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)


# ======================================================
# EVALUATION & EXPORT
# ======================================================
def evaluate_model(model, loader, device="cpu"):
    model.eval()
    all_preds, all_trues, all_peaks = [], [], []
    with torch.no_grad():
        for xe, xt, yc, _ in loader:
            xe, xt = xe.to(device), xt.to(device)
            pred, hm_logits = model(xe, xt)
            probs = torch.sigmoid(hm_logits)
            peaks = probs.amax(dim=(2, 3)).cpu().numpy()
            all_preds.append(pred.cpu().numpy())
            all_trues.append(yc.numpy())
            all_peaks.append(peaks)

    preds = np.concatenate(all_preds, axis=0)
    trues = np.concatenate(all_trues, axis=0)
    peaks = np.concatenate(all_peaks, axis=0)
    km_errors = haversine_km_np(preds[..., 0], preds[..., 1], trues[..., 0], trues[..., 1])
    lat_err = preds[..., 0] - trues[..., 0]
    lon_err = preds[..., 1] - trues[..., 1]
    return {
        "preds": preds,
        "trues": trues,
        "peaks": peaks,
        "km_errors": km_errors,
        "mean_km_error": float(km_errors.mean()),
        "median_km_error": float(np.median(km_errors)),
        "std_km_error": float(km_errors.std()),
        "mae_lat": float(np.abs(lat_err).mean()),
        "mae_lon": float(np.abs(lon_err).mean()),
        "rmse_lat": float(np.sqrt((lat_err ** 2).mean())),
        "rmse_lon": float(np.sqrt((lon_err ** 2).mean())),
        "per_step_mean_km": km_errors.mean(axis=0).tolist(),
        "per_step_median_km": np.median(km_errors, axis=0).tolist(),
    }


def evaluate_persistence(samples, indices):
    preds = np.stack([persistence_predict_coords(samples[i]) for i in indices], axis=0)
    trues = np.stack(
        [np.stack([samples[i]["target_lats"], samples[i]["target_lons"]], axis=-1) for i in indices],
        axis=0,
    )
    km_errors = haversine_km_np(preds[..., 0], preds[..., 1], trues[..., 0], trues[..., 1])
    lat_err = preds[..., 0] - trues[..., 0]
    lon_err = preds[..., 1] - trues[..., 1]
    return {
        "preds": preds,
        "km_errors": km_errors,
        "mean_km_error": float(km_errors.mean()),
        "median_km_error": float(np.median(km_errors)),
        "std_km_error": float(km_errors.std()),
        "mae_lat": float(np.abs(lat_err).mean()),
        "mae_lon": float(np.abs(lon_err).mean()),
        "rmse_lat": float(np.sqrt((lat_err ** 2).mean())),
        "rmse_lon": float(np.sqrt((lon_err ** 2).mean())),
        "per_step_mean_km": km_errors.mean(axis=0).tolist(),
        "per_step_median_km": np.median(km_errors, axis=0).tolist(),
    }


def export_test_predictions(samples, test_idx, utae_eval, pers_eval, out_csv=TEST_PRED_CSV):
    """Export real held-out 2024 predictions for Streamlit UI and evaluation notebook."""
    rows = []
    for row_i, sample_i in enumerate(test_idx):
        s = samples[sample_i]
        init_time = s["input_times"][-1]
        past_times_str = "|".join(t.strftime("%Y-%m-%d %H:%M:%S") for t in s["input_times"])
        past_lats_str = "|".join(f"{v:.4f}" for v in s["input_lats"])
        past_lons_str = "|".join(f"{v:.4f}" for v in s["input_lons"])

        for step in range(HORIZON):
            u_lat, u_lon = float(utae_eval["preds"][row_i, step, 0]), float(utae_eval["preds"][row_i, step, 1])
            p_lat, p_lon = float(pers_eval["preds"][row_i, step, 0]), float(pers_eval["preds"][row_i, step, 1])
            t_lat, t_lon = float(s["target_lats"][step]), float(s["target_lons"][step])
            rows.append(
                {
                    "sample_idx": int(sample_i),
                    "storm_id": s["sid"],
                    "storm_name": s["name"],
                    "season": s["year"],
                    "init_time": init_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "init_lat": round(float(s["input_lats"][-1]), 4),
                    "init_lon": round(float(s["input_lons"][-1]), 4),
                    "past_times": past_times_str,
                    "past_lats": past_lats_str,
                    "past_lons": past_lons_str,
                    "lead_step": step + 1,
                    "lead_hours": (step + 1) * 6,
                    "target_time": s["target_times"][step].strftime("%Y-%m-%d %H:%M:%S"),
                    "true_lat": round(t_lat, 4),
                    "true_lon": round(t_lon, 4),
                    "pred_lat": round(u_lat, 4),
                    "pred_lon": round(u_lon, 4),
                    "persistence_lat": round(p_lat, 4),
                    "persistence_lon": round(p_lon, 4),
                    "utae_error_km": round(float(utae_eval["km_errors"][row_i, step]), 3),
                    "persistence_error_km": round(float(pers_eval["km_errors"][row_i, step]), 3),
                    "heatmap_peak_prob": round(float(utae_eval["peaks"][row_i, step]), 4),
                    "model_version": MODEL_VERSION,
                }
            )
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    print(f"Exported real 2024 predictions ({len(df_out)} rows) to: {out_csv}")
    return df_out


def visualize_prediction(model, x_era5, x_track, sample, device="cpu"):
    """Plot predicted heatmaps and 6-step trajectory vs IBTrACS ground truth."""
    model.eval()
    with torch.no_grad():
        pred_coords, hm_logits = model(
            torch.from_numpy(x_era5[None]).to(device),
            torch.from_numpy(x_track[None]).to(device),
        )
    pred = pred_coords[0].cpu().numpy()
    probs = torch.sigmoid(hm_logits[0]).cpu().numpy()
    pers = persistence_predict_coords(sample)
    true_lats, true_lons = sample["target_lats"], sample["target_lons"]
    errors = haversine_km_np(pred[:, 0], pred[:, 1], true_lats, true_lons)

    fig, axes = plt.subplots(2, HORIZON, figsize=(18, 6), constrained_layout=True)
    for i in range(HORIZON):
        gt_hm = gaussian_heatmap(true_lats[i], true_lons[i])
        axes[0, i].imshow(gt_hm, origin="upper", extent=[LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], cmap="magma")
        axes[0, i].scatter(true_lons[i], true_lats[i], c="cyan", s=35, edgecolor="black")
        axes[0, i].set_title(f"True +{(i + 1) * 6}h")

        axes[1, i].imshow(probs[i], origin="upper", extent=[LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], cmap="magma")
        axes[1, i].scatter(pred[i, 1], pred[i, 0], c="lime", s=35, edgecolor="black")
        axes[1, i].scatter(true_lons[i], true_lats[i], c="cyan", s=25, edgecolor="black")
        axes[1, i].set_title(f"UTAE err={errors[i]:.1f} km")
        for ax in axes[:, i]:
            ax.set_xlim(LON_MIN, LON_MAX)
            ax.set_ylim(LAT_MIN, LAT_MAX)
            ax.set_xlabel("Lon")
            ax.set_ylabel("Lat")
    plt.show()

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot(sample["input_lons"], sample["input_lats"], "k.-", label="Past Track (T=5)")
    ax.plot(true_lons, true_lats, "o--", label="IBTrACS Ground Truth", color="#1f77b4")
    ax.plot(pers[:, 1], pers[:, 0], "s:", label="Persistence Baseline", color="#ff7f0e")
    ax.plot(pred[:, 1], pred[:, 0], "o-", label="U-TAE v2.0 Prediction", color="#d62728")
    ax.set_title(f"{sample['name']} ({sample['input_times'][-1].strftime('%Y-%m-%d %H:%M')}) | Mean={errors.mean():.1f} km")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.show()


# ======================================================
# TRAIN PIPELINE
# ======================================================
def train(epochs=50, batch_size=16, lr=8e-4, weight_decay=5e-3, seed=42):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)

    storm_df = load_ibtracs_tracks()
    samples = make_track_samples(storm_df)
    if not samples:
        raise RuntimeError("No continuous 5-input + 6-target samples found.")

    print(f"IBTrACS filtered rows: {len(storm_df)} | Continuous samples: {len(samples)}")
    x_era5, x_track, y_coords, y_hm = build_spatiotemporal_tensors(samples)
    train_idx, val_idx, test_idx = split_samples_strict(samples, seed=seed)

    train_storms = len({samples[i]["sid"] for i in train_idx})
    val_storms = len({samples[i]["sid"] for i in val_idx})
    test_storms = len({samples[i]["sid"] for i in test_idx})
    print(
        f"Strict split -> Train (2021-2023): {len(train_idx)} ({train_storms} storms) | "
        f"Val (2021-2023): {len(val_idx)} ({val_storms} storms) | "
        f"Test (2024): {len(test_idx)} ({test_storms} storms)"
    )

    def _loader(idxs, bs, shuffle=False):
        ds = TensorDataset(
            torch.from_numpy(x_era5[idxs]),
            torch.from_numpy(x_track[idxs]),
            torch.from_numpy(y_coords[idxs]),
            torch.from_numpy(y_hm[idxs]),
        )
        return DataLoader(ds, batch_size=bs, shuffle=shuffle)

    train_loader = _loader(train_idx, batch_size, shuffle=True)
    val_loader = _loader(val_idx, 32, shuffle=False)
    test_loader = _loader(test_idx, 32, shuffle=False)

    model = UTAE().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    hm_loss_fn = HeatmapLoss().to(device)

    best_val_km = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_km, total_hm = 0.0, 0.0
        for xe, xt, yc, yh in train_loader:
            xe, xt, yc, yh = xe.to(device), xt.to(device), yc.to(device), yh.to(device)
            pred, hm_logits = model(xe, xt)
            l_km = haversine_loss_torch(pred, yc)
            l_hm = hm_loss_fn(hm_logits, yh)
            loss = l_km + 3.0 * l_hm

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_km += l_km.item() * len(xe)
            total_hm += l_hm.item() * len(xe)

        scheduler.step()
        train_km = total_km / len(train_idx)
        train_hm = total_hm / len(train_idx)
        val_metrics = evaluate_model(model, val_loader, device)
        val_km = val_metrics["mean_km_error"]
        val_med = val_metrics["median_km_error"]

        history.append(
            {
                "epoch": epoch,
                "train_mean_km": round(train_km, 4),
                "train_hm_loss": round(train_hm, 4),
                "val_mean_km": round(val_km, 4),
                "val_median_km": round(val_med, 4),
            }
        )

        if val_km < best_val_km:
            best_val_km = val_km
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | train_km={train_km:.2f} | "
                f"val_km={val_km:.2f} (median={val_med:.2f})"
            )

    model.load_state_dict(best_state)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, CHECKPOINT_PATH)
    print(f"Saved best checkpoint (epoch {best_epoch}, val={best_val_km:.2f} km) -> {CHECKPOINT_PATH}")

    TRAIN_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(TRAIN_LOG_CSV, index=False)

    # Evaluate best checkpoint vs Persistence on held-out 2024 Test Set
    test_utae = evaluate_model(model, test_loader, device)
    test_pers = evaluate_persistence(samples, test_idx)
    export_test_predictions(samples, test_idx, test_utae, test_pers, TEST_PRED_CSV)

    summary = {
        "model_version": MODEL_VERSION,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best_epoch,
        "split": {
            "train_samples": len(train_idx),
            "train_storms": train_storms,
            "val_samples": len(val_idx),
            "val_storms": val_storms,
            "test_2024_samples": len(test_idx),
            "test_2024_storms": test_storms,
        },
        "val_best_mean_km": round(best_val_km, 3),
        "test_2024_utae": {
            "mean_km": round(test_utae["mean_km_error"], 3),
            "median_km": round(test_utae["median_km_error"], 3),
            "std_km": round(test_utae["std_km_error"], 3),
            "mae_lat_deg": round(test_utae["mae_lat"], 4),
            "mae_lon_deg": round(test_utae["mae_lon"], 4),
            "rmse_lat_deg": round(test_utae["rmse_lat"], 4),
            "rmse_lon_deg": round(test_utae["rmse_lon"], 4),
            "per_step_mean_km": [round(v, 2) for v in test_utae["per_step_mean_km"]],
            "per_step_median_km": [round(v, 2) for v in test_utae["per_step_median_km"]],
        },
        "test_2024_persistence": {
            "mean_km": round(test_pers["mean_km_error"], 3),
            "median_km": round(test_pers["median_km_error"], 3),
            "std_km": round(test_pers["std_km_error"], 3),
            "mae_lat_deg": round(test_pers["mae_lat"], 4),
            "mae_lon_deg": round(test_pers["mae_lon"], 4),
            "rmse_lat_deg": round(test_pers["rmse_lat"], 4),
            "rmse_lon_deg": round(test_pers["rmse_lon"], 4),
            "per_step_mean_km": [round(v, 2) for v in test_pers["per_step_mean_km"]],
            "per_step_median_km": [round(v, 2) for v in test_pers["per_step_median_km"]],
        },
    }
    METRICS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== HELD-OUT 2024 TEST SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return model, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-TAE v2.0 typhoon trajectory model.")
    parser.add_argument("--epochs", type=int, default=int(os.getenv("EPOCHS", 50)))
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", 16)))
    parser.add_argument("--lr", type=float, default=float(os.getenv("LEARNING_RATE", 8e-4)))
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
