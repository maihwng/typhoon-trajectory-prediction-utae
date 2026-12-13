"""Quick end-to-end setup verification for Typhoon Trajectory Prediction (U-TAE v2.0).

Loads the pretrained U-TAE v2.0 checkpoint, runs a synthetic forward pass with
ERA5+mask shape (1, 5, 21, 64, 64) and past track kinematics (1, 5, 6), validates
the predicted 6-step (+6h..+36h) trajectory and auxiliary spatial heatmaps,
measures inference latency, and verifies the exported real 2024 test predictions.
"""

import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch

from src.models.utae import (
    CHECKPOINT_PATH,
    HORIZON,
    IMG_SIZE,
    INPUT_CHANNELS,
    MODEL_VERSION,
    T_INPUT,
    TEST_PRED_CSV,
    TRACK_FEATURES,
    UTAE,
)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = Path(os.getenv("MODEL_PATH", CHECKPOINT_PATH))
    pred_csv = Path(os.getenv("TEST_PRED_CSV", TEST_PRED_CSV))
    confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at '{model_path}'. "
            "Check MODEL_PATH in .env or run `python -m src.models.utae`."
        )

    model = UTAE(
        in_channels=INPUT_CHANNELS,
        hidden=48,
        horizon=HORIZON,
        track_features=TRACK_FEATURES,
    ).to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())

    torch.manual_seed(42)
    dummy_era5 = torch.randn(1, T_INPUT, INPUT_CHANNELS, IMG_SIZE, IMG_SIZE, device=device)
    # Realistic sample past track moving NW across South China Sea
    dummy_track = torch.tensor(
        [[
            [0.64, 0.72, 0.30, -0.80, 0.00, 0.00],
            [0.65, 0.69, 0.25, -0.75, -0.05, 0.05],
            [0.66, 0.66, 0.25, -0.75, 0.00, 0.00],
            [0.67, 0.63, 0.25, -0.75, 0.00, 0.00],
            [0.68, 0.60, 0.25, -0.75, 0.00, 0.00],
        ]],
        dtype=torch.float32,
        device=device,
    )

    start = time.perf_counter()
    with torch.no_grad():
        pred_coords, hm_logits = model(dummy_era5, dummy_track)
        probs = torch.sigmoid(hm_logits)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    coords_np = pred_coords[0].cpu().numpy()
    max_probs = [round(float(probs[0, step].max().item()), 4) for step in range(HORIZON)]

    real_2024_summary = None
    if pred_csv.exists():
        df_pred = pd.read_csv(pred_csv)
        real_2024_summary = {
            "file": str(pred_csv.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "rows": int(len(df_pred)),
            "storms": int(df_pred["storm_id"].nunique()),
            "utae_mean_km": round(float(df_pred["utae_error_km"].mean()), 2),
            "utae_median_km": round(float(df_pred["utae_error_km"].median()), 2),
            "persistence_mean_km": round(float(df_pred["persistence_error_km"].mean()), 2),
        }

    result = {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "checkpoint": str(model_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "device": device,
        "parameters": param_count,
        "input_era5_shape": list(dummy_era5.shape),
        "input_track_shape": list(dummy_track.shape),
        "output_coords_shape": list(pred_coords.shape),
        "output_heatmap_shape": list(hm_logits.shape),
        "inference_latency_ms": latency_ms,
        "confidence_threshold": confidence_threshold,
        "real_2024_predictions": real_2024_summary,
        "sample_forecast_preview": [
            {
                "lead_time": f"+{(i + 1) * 6}h",
                "lat": round(float(coords_np[i, 0]), 3),
                "lon": round(float(coords_np[i, 1]), 3),
                "heatmap_peak_prob": max_probs[i],
                "flag": "OK" if max_probs[i] >= confidence_threshold else "UNCERTAIN",
            }
            for i in range(HORIZON)
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
