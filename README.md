# Typhoon Trajectory Prediction using U-TAE

A reproducible deep learning pipeline and interactive visualization application for forecasting tropical cyclone center trajectories over the South China Sea (`0°N–25°N, 100°E–125°E`) using a **U-shaped Temporal Attention Encoder (`U-TAE v2.0`)** trained on multi-level ERA5 meteorological reanalysis and NOAA IBTrACS best-track records (2021–2024).

Designed for meteorology students, data scientists, and disaster-preparedness researchers who need an end-to-end, leak-free spatiotemporal baseline mapping 5 consecutive 6-hour atmospheric + track observations (`30h` history) to 6 future storm-center coordinates and spatial probability heatmaps (`+6h` to `+36h`).

**Scope of this version (`v2.0.0`):**
- Data acquisition & preprocessing pipelines for Copernicus ERA5 (`.nc`) and NOAA IBTrACS (`.csv`)
- PyTorch `UTAE` / `LTAE2d` trajectory model (`71,906` parameters) combining storm-centered spatial attention over 21 ERA5+mask channels with a GRU past-track kinematic encoder
- Strict zero-leakage evaluation: Train/Val on storm-grouped 2021–2023 seasons, held-out Test on unseen 2024 season (**11 storms, 130 windows, 780 forecast points**), benchmarked against a **Persistence Baseline**
- Pretrained checkpoint (`models/utae_era5_ibtracs.pt`) and exported **real** 2024 test predictions (`data/sample/test_2024_predictions.csv`) — **no simulated/mock predictions**
- Interactive Streamlit + Folium map UI comparing real U-TAE v2.0 forecasts, Persistence Baseline, and IBTrACS Ground Truth (e.g., Typhoon YAGI)

---

## 1. System Overview

### Architecture & Processing Flow

```text
+---------------------------+     +---------------------------------+     +----------------------------------+
|  1. Raw Meteorological    |     |  2. Preprocessing & Sync        |     |  3. AI Model (U-TAE v2.0)        |
|  - ERA5 NetCDF (20 ch)    | --> |  - 6h temporal alignment        | --> |  - Conv2d Spatial Encoder        |
|  - IBTrACS Best-Track CSV |     |  - 21ch (ERA5 + past mask) 64x64|     |  - LTAE2d + Storm-Centered Pool  |
+---------------------------+     |  - Past track kinematics (5x6)  |     |  - GRU Track + Residual Head     |
                                  +---------------------------------+     +----------------+-----------------+
                                                                                           |
                                                                                           v
+---------------------------+     +---------------------------------+     +----------------------------------+
|  5. Interactive UI & EDA  |     |  4. Evaluation & Export         |     |  Model Outputs                   |
|  - Streamlit + Folium Map | <-- |  - Haversine km error (+6..+36h)| <-- |  - Coordinates: (B, 6, 2)        |
|  - Notebooks & Plots      |     |  - Comparison vs. Persistence   |     |  - Aux Heatmaps: (B, 6, 64, 64)  |
+---------------------------+     +---------------------------------+     +----------------------------------+
```

- **Local execution**: All data preprocessing, model training, evaluation, and the Streamlit UI run locally (no external backend server required once data is downloaded).
- **AI model invocation**:
  - **Training & Live Evaluation**: `src/models/utae.py` and `notebooks/demo.ipynb` load real ERA5 + IBTrACS data and train/evaluate `models/utae_era5_ibtracs.pt` (`utae_era5_ibtracs_v2.0`).
  - **Quick Smoke Verification**: `scripts/verify_setup.py` loads `models/utae_era5_ibtracs.pt` locally on CPU/GPU (~`17 ms` latency) and checks `data/sample/test_2024_predictions.csv` without needing the 1.5 GB raw ERA5 files.
  - **Interactive Web Map**: `app/app.py` renders **real** held-out 2024 U-TAE v2.0 inference outputs exported directly by `src/models/utae.py` to `data/sample/test_2024_predictions.csv`.

### Repository Structure

```text
typhoon-trajectory-prediction-utae/
├── app/
│   └── app.py                             # Streamlit + Folium UI showing real 2024 U-TAE v2.0 forecasts
├── data/
│   ├── raw/                               # (Gitignored) Place raw IBTrACS CSV & ERA5_Data/*.nc here
│   ├── processed/                         # (Gitignored) Generated cleaned CSVs & HDF5 datasets
│   └── sample/                            # Lightweight files (<720 KB total) for instant local run
│       ├── test_2024_predictions.csv      # 780 real held-out 2024 U-TAE v2.0 & Persistence forecasts
│       ├── ibtracs_wp_clean_core_2021_2024.csv
│       └── yagi.json
├── models/
│   └── utae_era5_ibtracs.pt               # Pretrained U-TAE v2.0 checkpoint (298 KB, 71,906 params)
├── notebooks/
│   ├── demo.ipynb                         # Live ERA5 + IBTrACS -> U-TAE v2.0 -> 2024 test & YAGI plots
│   ├── evaluate_model_metrics.ipynb       # Quantitative U-TAE v2.0 vs. Persistence evaluation on 2024
│   ├── label.ipynb                        # Gaussian storm-mask visualization (Typhoon YAGI)
│   └── visualize_typhoon_dataset.ipynb    # 3-layer EDA: IBTrACS CSV, ERA5 NetCDF, HDF5 masks
├── results/
│   ├── figures/
│   │   ├── utae_v2_learning_curve.png     # U-TAE v2.0 Train vs. Val Haversine km curve (50 epochs)
│   │   ├── utae_v2_test2024_comparison.png# Held-out 2024 error by lead time (U-TAE v2.0 vs. Persistence)
│   │   ├── UTAE_loss_plot.png             # Legacy v1.0 30-epoch loss curve
│   │   └── RAM_UTAE_plot.png              # Legacy v1.0 30-epoch GPU VRAM curve
│   └── logs/
│       ├── utae_v2_training.csv           # Per-epoch U-TAE v2.0 train/val metrics (50 epochs)
│       ├── utae_v2_metrics.json           # Reproducible 2024 test summary (U-TAE v2.0 vs. Persistence)
│       ├── UTAE.txt                       # Legacy v1.0 loss log
│       └── RAM_UTAE.txt                   # Legacy v1.0 VRAM log
├── scripts/
│   ├── inspect_era5.py                    # Inspect NetCDF dimensions and variables
│   ├── verify_setup.py                    # Zero-data model, latency, and prediction-file verification
│   ├── visualize_loss.py                  # Plot train/valid loss curve from text log
│   └── visualize_ram.py                   # Plot GPU VRAM usage from text log
├── src/
│   ├── data/
│   │   ├── download_era5.py               # Copernicus CDS API downloader (reads keys from .env)
│   │   ├── generate_storm_labels.py       # Generate Gaussian storm masks -> HDF5 (T=5)
│   │   ├── preprocess_ibtracs.py          # Clean IBTrACS, 3h interpolation, kinematics & QC report
│   │   └── spatiotemporal_pipeline.py     # Align ERA5 + IBTrACS into spatiotemporal HDF5
│   └── models/
│       └── utae.py                        # U-TAE v2.0, LTAE2d, Haversine loss, train, eval & export
├── .env.example                           # Environment variable template (no real secrets)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 2. Environment

| Component | Version / Requirement | Notes |
|---|---|---|
| **OS** | Windows 10 / 11 (64-bit), Ubuntu 22.04+ | Tested on Windows 11 (`10.0.26300`) |
| **Python** | `3.11.9` (`3.10`–`3.11` compatible) | Avoid untested Python `3.13+` wheels for `netCDF4` / `h5netcdf` |
| **Deep Learning** | `torch>=2.1.0` (tested `2.11.0+cpu`) | Runs fast on CPU (`~17 ms` inference, `~2 min` full 50-epoch training) |
| **Data & Geo Stack** | `numpy`, `pandas`, `xarray`, `h5netcdf`, `netCDF4`, `h5py`, `opencv-python` | Installed via `requirements.txt` (`h5netcdf` avoids Windows Unicode path issues) |
| **Web Demo UI** | `streamlit>=1.35.0`, `folium>=0.16.0`, `streamlit-folium>=0.20.0` | Runs locally on port `8501` |
| **AI Model File** | `models/utae_era5_ibtracs.pt` (`298 KB`) | Included in repository (`v2.0.0`) |
| **Hardware (Demo / Verify)** | CPU 4 cores, RAM 8 GB, ~200 MB free disk | Sufficient for `verify_setup.py`, `app/app.py`, and `evaluate_model_metrics.ipynb` |
| **Hardware (Full Retraining)** | CPU 8+ cores (or GPU), RAM 16 GB, ~2 GB free disk | Full 50-epoch retraining on 2021–2024 ERA5 takes ~2 minutes on a 20-thread CPU |

---

## 3. Setup

Run all commands from the **repository root directory** (`typhoon-trajectory-prediction-utae/`).

### 1. Clone the repository

```bash
git clone https://github.com/maihwng/typhoon-trajectory-prediction-utae.git
cd typhoon-trajectory-prediction-utae
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env`:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Edit `.env` if you plan to download raw ERA5 data or override default paths (see [Section 4: Configuration](#4-configuration-env)).

### 5. (Optional) Obtain raw ERA5 + IBTrACS data for full retraining

Heavy raw datasets (~1.6 GB total) are intentionally excluded from Git. You do **not** need them to run `scripts/verify_setup.py`, `app/app.py`, or `notebooks/evaluate_model_metrics.ipynb`.

To retrain `src/models/utae.py` from scratch or run `notebooks/demo.ipynb`:
1. Download NOAA IBTrACS Western Pacific CSV (`ibtracs.WP.list.v04r01.csv`) from [NOAA NCEI IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive) and place it at:
   ```text
   data/raw/ibtracs.WP.list.v04r01.csv
   ```
2. Set `CDS_API_KEY` in `.env` (from your [Copernicus CDS](https://cds.climate.copernicus.eu/) account) and download ERA5 NetCDF files (`surface_2021..2024.nc` and `pressure_2021..2024.nc`) into `data/raw/ERA5_Data/`:
   ```bash
   python src/data/download_era5.py
   ```

### Expected Setup Checklist

Before proceeding, confirm:
- Your terminal prompt shows `(.venv)`
- `python --version` prints `Python 3.11.x` (or `3.10.x`)
- `models/utae_era5_ibtracs.pt` exists (`298,237` bytes)
- `data/sample/test_2024_predictions.csv` exists (`780` rows)

---

## 4. Configuration (`.env`)

Create `.env` from `.env.example`. **Never commit `.env` or real API keys to Git.**

| Variable | Default / Example | Description |
|---|---|---|
| `CDS_API_URL` | `https://cds.climate.copernicus.eu/api` | Copernicus Climate Data Store API endpoint |
| `CDS_API_KEY` | `your_cds_api_key_here` | Personal CDS API token (required only for `src/data/download_era5.py`) |
| `ERA5_DIR` | `data/raw/ERA5_Data` | Directory containing `surface_YYYY.nc` and `pressure_YYYY.nc` |
| `IBTRACS_RAW_CSV` | `data/raw/ibtracs.WP.list.v04r01.csv` | Path to raw NOAA IBTrACS Western Pacific CSV |
| `IBTRACS_CLEAN_CSV` | `data/sample/ibtracs_wp_clean_core_2021_2024.csv` | Cleaned IBTrACS track CSV |
| `TEST_PRED_CSV` | `data/sample/test_2024_predictions.csv` | Real held-out 2024 predictions CSV read by `app/app.py` |
| `LABEL_H5_PATH` | `data/processed/SCS_Typhoon_Dataset_T5.h5` | Output path for HDF5 Gaussian mask sequences |
| `MODEL_PATH` | `models/utae_era5_ibtracs.pt` | Path to the PyTorch U-TAE v2.0 checkpoint file |
| `CONFIDENCE_THRESHOLD` | `0.50` | Auxiliary heatmap peak probability threshold (`>= 0.50` = `OK`, `< 0.50` = `UNCERTAIN`) |
| `EPOCHS` | `50` | Default training epochs for `src/models/utae.py` |
| `BATCH_SIZE` | `16` | Default training batch size |
| `LEARNING_RATE` | `0.0008` | AdamW initial learning rate (CosineAnnealingLR schedule) |

---

## 5. Run & Verify

Run all commands from the **repository root directory** with `.venv` activated.

### A. Quick Model & Environment Verification (No Raw ERA5 Needed)

```bash
python scripts/verify_setup.py
```

**Expected output:**
```json
{
  "status": "ok",
  "model_version": "utae_era5_ibtracs_v2.0",
  "checkpoint": "models/utae_era5_ibtracs.pt",
  "device": "cpu",
  "parameters": 71906,
  "input_era5_shape": [1, 5, 21, 64, 64],
  "input_track_shape": [1, 5, 6],
  "output_coords_shape": [1, 6, 2],
  "output_heatmap_shape": [1, 6, 64, 64],
  "inference_latency_ms": 16.77,
  "confidence_threshold": 0.5,
  "real_2024_predictions": {
    "file": "data/sample/test_2024_predictions.csv",
    "rows": 780,
    "storms": 11,
    "utae_mean_km": 136.86,
    "utae_median_km": 101.3,
    "persistence_mean_km": 146.06
  }
}
```
> Note: Inference latency varies slightly by hardware (`~15–40 ms` on CPU).

### B. Launch the Interactive Typhoon Forecast UI (Streamlit)

```bash
streamlit run app/app.py
```

**Expected output:**
```text
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open `http://localhost:8501` in your browser. You will see the interactive Folium map displaying **real U-TAE v2.0 forecasts** for **Typhoon YAGI (2024)** (and all 10 other 2024 South China Sea typhoons) alongside IBTrACS Ground Truth, the Persistence Baseline, and live Haversine km error metrics.

### C. Full Retraining & Reproducing `test_2024_predictions.csv` (Requires Raw ERA5 + IBTrACS)

```bash
python -m src.models.utae --epochs 50 --batch-size 16 --lr 0.0008
```

**Expected final output:**
```text
Saved best checkpoint (epoch 12, val=113.46 km) -> .../models/utae_era5_ibtracs.pt
Exported real 2024 predictions (780 rows) to: .../data/sample/test_2024_predictions.csv
```

---

## 6. Usage

### Interactive Web UI (`app/app.py`)

1. Start the app with `streamlit run app/app.py` and open `http://localhost:8501`.
2. In the sidebar, choose any of the **11 unseen 2024 South China Sea typhoons** (defaults to **YAGI**).
3. Move the **Forecast Initialization Window** slider to inspect any 6-hour forecast initialization time `T0`.
4. Toggle **Persistence Baseline** and **Timestamp Labels** on/off and review:
   - **KPI cards**: Window Mean Error (U-TAE v2.0 vs. Persistence), `+24h` error, and `+36h` error
   - **Map overlay**: Solid Black (past `T=5`), Dashed Blue (IBTrACS ground truth), Solid Red (real U-TAE v2.0 forecast), Dotted Orange (Persistence Baseline)
   - **Error table**: Step-by-step predicted coordinates and Haversine km error for `+6h` to `+36h`

### Data & Utility CLI Scripts

Run from the repository root:

```bash
# Clean raw IBTrACS CSV -> 3h interpolated tracks + QC report
python src/data/preprocess_ibtracs.py

# Generate Gaussian storm-mask HDF5 sequences (T=5)
python src/data/generate_storm_labels.py

# Inspect a downloaded ERA5 NetCDF file
python scripts/inspect_era5.py data/raw/ERA5_Data/pressure_2021.nc

# Plot legacy v1.0 text logs
python scripts/visualize_loss.py results/logs/UTAE.txt -o results/figures/UTAE_loss_plot.png
python scripts/visualize_ram.py results/logs/RAM_UTAE.txt -o results/figures/RAM_UTAE_plot.png
```

### Jupyter Notebooks

```bash
jupyter notebook notebooks/
```

| Notebook | Purpose | Data Required |
|---|---|---|
| `notebooks/evaluate_model_metrics.ipynb` | Full quantitative evaluation of **real** 2024 U-TAE v2.0 vs. Persistence predictions (MAE, RMSE, lead-time curves, per-storm table) | Included `data/sample/test_2024_predictions.csv` |
| `notebooks/demo.ipynb` | Live ERA5 + IBTrACS inference with `models/utae_era5_ibtracs.pt`, 2024 test metrics, and Typhoon YAGI heatmap + trajectory plots | Raw ERA5 + IBTrACS + `models/utae_era5_ibtracs.pt` |
| `notebooks/visualize_typhoon_dataset.ipynb` | Visualizes all 3 data layers (IBTrACS tracks, ERA5 MSLP/wind/RH overlays, HDF5 mask sequences) | Raw ERA5 + IBTrACS + `SCS_Typhoon_Dataset_T5.h5` |
| `notebooks/label.ipynb` | Demonstrates Gaussian storm-mask rendering for Typhoon YAGI (`2024-09-09 12:00 UTC`) | Raw IBTrACS CSV |

---

## 7. AI Model

### Model Specification

| Field | Specification |
|---|---|
| **Model Name / Version** | `utae_era5_ibtracs.pt` (`utae_era5_ibtracs_v2.0`) |
| **Architecture** | `UTAE` = 2-stage strided Conv2d Spatial Encoder (`64→32→16`) + `LTAE2d` (4-head Multi-Head Temporal Attention + LayerNorm) + Storm-Centered Spatial Attention Pooling + 1-layer GRU Past-Track Encoder (`6→48`) + Residual Trajectory Head + Auxiliary Heatmap Decoder |
| **Parameters / Size** | `71,906` trainable parameters / `298 KB` (`.pt` state dict) |
| **Inference Latency** | `~17 ms` per sample on CPU (`torch 2.11.0+cpu`) |
| **Task** | 6-step (`+6h` to `+36h`) tropical cyclone center trajectory regression + auxiliary spatial probability heatmaps |
| **Spatial Domain** | South China Sea: Latitude `0.0°N–25.0°N`, Longitude `100.0°E–125.0°E` |
| **Inputs** | (1) `x_era5`: `(B, 5, 21, 64, 64)` — 20 standardized ERA5 channels (`msl, sst, u10, v10, tcwv`; `r, vo, u, v, z` at `850, 500, 200 hPa`) + 1 past storm-center Gaussian mask channel; (2) `x_track`: `(B, 5, 6)` — normalized `(lat, lon)`, 6h velocity `(dlat, dlon)`, and acceleration `(ddlat, ddlon)` |
| **Outputs** | (1) `pred_coords`: `(B, 6, 2)` predicted `(lat, lon)` for `+6h..+36h`; (2) `hm_logits`: `(B, 6, 64, 64)` auxiliary spatial probability heatmaps |
| **Training Loss** | Differentiable spherical **Haversine Distance Loss (km)** + `3.0 × BCEWithLogitsLoss(pos_weight=20.0)` on auxiliary heatmaps |
| **Confidence Threshold** | Auxiliary heatmap `peak_prob >= 0.50` -> `OK`; `< 0.50` -> `UNCERTAIN` (flag for human review) |

### Data Split & Benchmark Results (Zero Data Leakage)

- **Strict Temporal & Storm-Grouped Split** (`422` continuous 11-step windows from `870` filtered 2021–2024 South China Sea IBTrACS records):
  - **Train (2021–2023):** `228` windows (`20` storms)
  - **Validation (2021–2023):** `64` windows (`5` disjoint storms) -> Best checkpoint selected at **Epoch 12 (`Val Mean = 113.46 km`)**
  - **Held-Out Test (2024):** `130` windows (`11` completely unseen storms: `YAGI`, `PRAPIROON`, `TRAMI`, `YINXING`, `TORAJI`, `MAN-YI`, `USAGI`, `KRATHON`, `SOULIK`, `PABUK`, `UNNAMED`)

| Model / Version | Split | Overall Mean (km) | Overall Median (km) | MAE Lat (°) | MAE Lon (°) | +6h (km) | +12h (km) | +18h (km) | +24h (km) | +30h (km) | +36h (km) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **U-TAE v1.0** (legacy heatmap argmax) | 2021–2024 random val | `280.29` | `161.74` | — | — | `182.62` | `228.93` | `271.18` | `323.36` | `325.07` | `350.61` |
| **Persistence Baseline** (linear extrap.) | **Held-out 2024 Test** | `146.06` | `108.41` | `0.775` | `0.959` | `31.04` | `68.79` | `111.77` | `162.00` | `220.16` | `282.60` |
| **U-TAE v2.0** (this release) | **Held-out 2024 Test** | **`136.86`** | **`101.30`** | **`0.682`** | **`0.926`** | **`31.42`** | **`69.26`** | **`108.29`** | **`151.78`** | **`202.43`** | **`257.95`** |

- **Key Result**: On the unseen 2024 season, **U-TAE v2.0** cuts overall error by **51.2%** vs. legacy v1.0 (`280.29 -> 136.86 km`) and outperforms the Persistence Baseline by **9.20 km (`-6.3%`)** overall — with gains growing steadily at longer lead times (`-10.22 km` at `+24h`, `-17.73 km` at `+30h`, and **`-24.65 km` / `-8.7%` at `+36h`**).

| U-TAE v2.0 Learning Curve (2021–2023) | Held-Out 2024 Test Error vs. Persistence |
|---|---|
| ![U-TAE v2.0 Learning Curve](results/figures/utae_v2_learning_curve.png) | ![Held-Out 2024 Comparison](results/figures/utae_v2_test2024_comparison.png) |

### Known Limitations

1. **Limited 4-year training sample (`228` training windows)**: Training spans only 2021–2023 (`20` storms), which limits generalization on rare recurving or stalling typhoons; expanding ERA5 + IBTrACS to 20–30 years is the highest-leverage next step.
2. **Coarse spatial grid (`64 × 64` over `25° × 25°`)**: Each grid cell spans ~`0.40°` (~`44 km`), limiting fine-scale eye-wall structure representation in ERA5 features.
3. **Single-storm framing**: Each sample tracks one target storm at a time; binary typhoon interactions (Fujiwhara effect) are not explicitly modeled in the track encoder.
4. **Offline ERA5 reanalysis inputs**: Model training and `demo.ipynb` rely on historical ERA5 reanalysis rather than real-time operational NWP analyses (GFS/ECMWF IFS).
5. **Not for operational warning**: Academic research prototype only; must not replace official forecasts from NCHMF, JMA, or JTWC.

---

## 8. Troubleshooting

| Error / Symptom | Possible Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` (or `streamlit`, `h5netcdf`) | Virtual environment is not activated or dependencies not installed | Activate `.venv` and run `pip install -r requirements.txt` |
| `FileNotFoundError: Model checkpoint not found` | Wrong working directory or invalid `MODEL_PATH` in `.env` | Run commands from repository root and verify `models/utae_era5_ibtracs.pt` exists |
| `RuntimeError: Missing CDS_API_KEY environment variable` | `.env` not created or `CDS_API_KEY` left empty | Copy `.env.example` to `.env` and add your Copernicus CDS API key |
| `FileNotFoundError: Missing ERA5 files for YYYY` | Heavy ERA5 `.nc` files have not been downloaded yet | Run `python src/data/download_era5.py` or place `.nc` files under `data/raw/ERA5_Data/` |
| `Port 8501 is already in use` (Streamlit) | Another Streamlit instance is running | Run `streamlit run app/app.py --server.port 8502` or stop the existing process |
| `FileNotFoundError` from `netCDF4` on Windows | C `libnetcdf` fails on non-ASCII folder names (e.g., Vietnamese accents) | Install `h5netcdf` (`pip install h5netcdf`, used by default in `utae.py`) or clone into an ASCII-only path |
| `CUDA out of memory` during training | GPU VRAM limit reached | Pass `--batch-size 4` (or `BATCH_SIZE=4` in `.env`), or run on CPU (~2 min total) |

---

## 9. Maintainers & Version History

- **Author / Maintainer**: Group 3 — Time Series Project (`@maihwng`, `maithithuhuongxv@gmail.com`)
- **Repository**: [github.com/maihwng/typhoon-trajectory-prediction-utae](https://github.com/maihwng/typhoon-trajectory-prediction-utae)
- **Version**: `v2.0.0` (upgraded from `v1.0.0`: storm-centered U-TAE + past-track fusion, strict 2024 holdout evaluation, removed all simulated demo predictions)
- **Last Updated**: `2026-12-13`
