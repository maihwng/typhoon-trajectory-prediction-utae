"""Quick end-to-end setup verification for Typhoon Trajectory Prediction (U-TAE).

Loads the pretrained UTAE/LTAE checkpoint, runs a synthetic 5-step ERA5-shaped
forward pass (1, 5, 20, 64, 64) -> (1, 6, 64, 64), decodes 6-step (+6h..+36h)
typhoon center coordinates, measures inference latency, and verifies sample data
required by the Streamlit web demo.
"""

import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.models.utae import (
    CHECKPOINT_PATH,
    HORIZON,
    IMG_SIZE,
    INPUT_CHANNELS,
    MODEL_VERSION,
    T_INPUT,
    UTAE,
    extract_centers_from_logits,
)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = Path(os.getenv("MODEL_PATH", CHECKPOINT_PATH))
    sample_csv = PROJECT_ROOT / "data" / "sample" / "ibtracs_wp_clean_core_2021_2024.csv"
    confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at '{model_path}'. "
            "Check MODEL_PATH in .env or ensure models/utae_era5_ibtracs.pt exists."
        )

    model = UTAE(in_channels=INPUT_CHANNELS, hidden=64, horizon=HORIZON).to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())

    torch.manual_seed(42)
    dummy_input = torch.randn(1, T_INPUT, INPUT_CHANNELS, IMG_SIZE, IMG_SIZE, device=device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = model(dummy_input)
        probs = torch.sigmoid(logits)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    centers = extract_centers_from_logits(logits)[0]
    max_probs = [round(float(probs[0, step].max().item()), 4) for step in range(HORIZON)]
    avg_peak_conf = round(sum(max_probs) / len(max_probs), 4)

    result = {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "checkpoint": str(model_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "device": device,
        "parameters": param_count,
        "input_shape": list(dummy_input.shape),
        "output_shape": list(logits.shape),
        "inference_latency_ms": latency_ms,
        "confidence_threshold": confidence_threshold,
        "sample_csv_ready": sample_csv.exists(),
        "sample_forecast_preview": [
            {
                "lead_time": f"+{(i + 1) * 6}h",
                "lat": round(lat, 3),
                "lon": round(lon, 3),
                "peak_prob": max_probs[i],
                "flag": "OK" if max_probs[i] >= confidence_threshold else "UNCERTAIN",
            }
            for i, (lat, lon) in enumerate(centers)
        ],
        "mean_peak_probability": avg_peak_conf,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
