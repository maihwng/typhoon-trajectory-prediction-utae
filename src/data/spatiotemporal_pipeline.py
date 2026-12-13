import os
from pathlib import Path
import pandas as pd
import numpy as np
import xarray as xr
import cv2
import h5py
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# =========================
# CONFIG
# =========================
LON_MIN, LON_MAX = 100, 125
LAT_MIN, LAT_MAX = 0, 25
IMG_SIZE = 96
TIME_FREQ = "6H"
T_WINDOW = 5


# =========================
# 1. LOAD & CLEAN IBTrACS
# =========================
def load_ibtracs(csv_path):
    df = pd.read_csv(csv_path, skiprows=[1])

    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"])

    df = df[
        (df["BASIN"] == "WP") &
        (df["ISO_TIME"].dt.year.between(2021, 2024)) &
        (df["LAT"].between(LAT_MIN, LAT_MAX)) &
        (df["LON"].between(LON_MIN, LON_MAX))
    ]

    df = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)

    return df


# =========================
# 2. LOAD ERA5 (.nc FOLDER) - FIXED
# =========================
def load_era5(folder_path):

    files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.endswith(".nc")
    ]

    ds = xr.open_mfdataset(files, combine="by_coords")

    ds = ds.sel(
        longitude=slice(LON_MIN, LON_MAX),
        latitude=slice(LAT_MAX, LAT_MIN),
        time=slice("2021-01-01", "2025-12-31")
    )

    ds = ds.resample(time=TIME_FREQ).mean()

    return ds


# =========================
# 3. COORD → PIXEL
# =========================
def to_pixel(lat, lon):
    x = int((lon - LON_MIN) / (LON_MAX - LON_MIN) * IMG_SIZE)
    y = int((LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * IMG_SIZE)
    return x, y


# =========================
# 4. CREATE STORM MASKS
# =========================
def create_masks(df):
    masks = []

    for t in tqdm(df["ISO_TIME"].unique(), desc="Creating masks"):

        frame = df[df["ISO_TIME"] == t]

        mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

        for _, row in frame.iterrows():
            x, y = to_pixel(row["LAT"], row["LON"])

            if 0 <= x < IMG_SIZE and 0 <= y < IMG_SIZE:
                cv2.circle(mask, (x, y), 2, 1, -1)

        masks.append((t, mask))

    return masks


# =========================
# 5. ALIGN ERA5 + IBTrACS
# =========================
def align_data(ds, masks):
    data = []

    for t, mask in tqdm(masks, desc="Aligning ERA5"):

        try:
            era = ds.sel(time=t)

            var = era["msl"].values
            var = cv2.resize(var, (IMG_SIZE, IMG_SIZE))

            data.append((t, var, mask))

        except:
            continue

    return data


# =========================
# 6. BUILD TIME SERIES
# =========================
def build_dataset(data, T=5):
    X, Y = [], []

    for i in tqdm(range(len(data) - T), desc="Building sequences"):

        x_seq = []

        for j in range(i, i + T):
            x_seq.append(data[j][2])  # mask

        y = data[i + T][2]

        X.append(np.array(x_seq))
        Y.append(y)

    return np.array(X), np.array(Y)


# =========================
# 7. SAVE H5
# =========================
def save_h5(X, Y, path="final_dataset.h5"):
    with h5py.File(path, "w") as f:
        f.create_dataset("inputs", data=X, compression="gzip")
        f.create_dataset("labels", data=Y, compression="gzip")

    print("Saved:", path)


# =========================
# MAIN PIPELINE
# =========================
if __name__ == "__main__":

    ibtracs_path = Path(os.getenv("IBTRACS_RAW_CSV", PROJECT_ROOT / "data" / "raw" / "ibtracs.WP.list.v04r01.csv"))
    era5_folder = Path(os.getenv("ERA5_DIR", PROJECT_ROOT / "data" / "raw" / "ERA5_Data"))
    output_h5 = PROJECT_ROOT / "data" / "processed" / "final_dataset.h5"
    output_h5.parent.mkdir(parents=True, exist_ok=True)

    print("Loading IBTrACS...")
    df = load_ibtracs(str(ibtracs_path))

    print("Loading ERA5...")
    ds = load_era5(str(era5_folder))

    print("Creating masks...")
    masks = create_masks(df)

    print("Aligning data...")
    data = align_data(ds, masks)

    print("Building dataset...")
    X, Y = build_dataset(data, T_WINDOW)

    print("Final shapes:")
    print("X:", X.shape)
    print("Y:", Y.shape)

    print("Saving...")
    save_h5(X, Y, str(output_h5))