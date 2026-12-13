# Typhoon Trajectory Prediction using U-TAE

A deep learning pipeline and interactive visualization prototype for forecasting tropical cyclone center trajectories over the South China Sea (`0°N–25°N, 100°E–125°E`) using a **U-shaped Temporal Attention Encoder (U-TAE / L-TAE)** trained on multi-level ERA5 meteorological reanalysis and IBTrACS best-track records (2021–2024).

Designed for meteorology students, data scientists, and disaster-preparedness researchers who need a reproducible spatiotemporal baseline that maps 5 consecutive 6-hour atmospheric grids (`30h` history) to 6 future storm-center probability heatmaps (`+6h` to `+36h`).

**Scope of this version (`v1.0.0`):**
- Data acquisition & preprocessing pipelines for Copernicus ERA5 (`.nc`) and NOAA IBTrACS (`.csv`)
- PyTorch `UTAE` / `LTAE2d` heatmap trajectory prediction model (`84,198` parameters) with Haversine km evaluation
- Pretrained checkpoint (`models/utae_era5_ibtracs.pt`) and zero-download setup verification script
- Interactive Streamlit + Folium map demo for inspecting 2024 Western Pacific storms (e.g., Typhoon YAGI)
- Reproducible Jupyter notebooks for EDA, model inference, and metric analysis

---

## 1. System Overview

### Architecture & Processing Flow

```text
+---------------------------+     +------------------------------+     +-------------------------------+
|  1. Raw Meteorological    |     |  2. Preprocessing & Align    |     |  3. AI Model (U-TAE / L-TAE)  |
|  - ERA5 NetCDF (20 ch)    | --> |  - 6h/3h temporal sync       | --> |  - Spatial Conv2d Encoder     |
|  - IBTrACS Best-Track CSV |     |  - 64x64 grid & z-score norm |     |  - LTAE2d Temporal Attention  |
+---------------------------+     +------------------------------+     |  - 6-step Heatmap Decoder     |
                                                                       +---------------+---------------+
                                                                                       |
                                                                                       v
+---------------------------+     +------------------------------+     +-------------------------------+
|  5. Outputs & Demo UI     |     |  4. Post-processing & Eval   |     |  Predicted Heatmaps           |
|  - Streamlit + Folium Map | <-- |  - argmax -> (Lat, Lon)      | <-- |  - Shape: (B, 6, 64, 64)      |
|  - Loss/VRAM & Track Plots|     |  - Haversine km error        |     |  - Lead times: +6h to +36h    |
+---------------------------+     +------------------------------+     +-------------------------------+
```

- **Local execution**: All data preprocessing, training, evaluation, and Streamlit UI run locally (no external backend server required after downloading ERA5/IBTrACS data).
- **AI model invocation**:
  - **Training / Batch Evaluation**: `src/models/utae.py` and `notebooks/demo.ipynb` load `models/utae_era5_ibtracs.pt` and run PyTorch inference on `(B, 5, 20, 64, 64)` ERA5 tensors.
  - **Quick Smoke Verification**: `scripts/verify_setup.py` loads `models/utae_era5_ibtracs.pt` locally on CPU/GPU without requiring the 1.5 GB raw ERA5 files.
  - **Interactive Map Demo**: `app/app.py` runs locally via Streamlit using the included lightweight 2021–2024 track sample (`data/sample/ibtracs_wp_clean_core_2021_2024.csv`) in simulation mode.

### Repository Structure

```text
typhoon-trajectory-prediction-utae/
├── app/
│   └── app.py                             # Streamlit + Folium interactive 2024 typhoon forecast demo
├── data/
│   ├── raw/                               # (Gitignored) Place raw IBTrACS CSV & ERA5_Data/*.nc here
│   ├── processed/                         # (Gitignored) Generated cleaned CSVs & HDF5 datasets
│   └── sample/                            # Lightweight sample tracks included for instant demo
│       ├── ibtracs_wp_clean_core_2021_2024.csv
│       └── yagi.json
├── models/
│   └── utae_era5_ibtracs.pt               # Pretrained UTAE weights (346 KB, v1.0)
├── notebooks/
│   ├── demo.ipynb                         # Full ERA5 + IBTrACS -> UTAE -> Heatmap -> Km error demo
│   ├── evaluate_model_metrics.ipynb       # MAE, RMSE, and Haversine error analysis by lead time
│   ├── label.ipynb                        # Gaussian storm-mask visualization (Typhoon YAGI)
│   └── visualize_typhoon_dataset.ipynb    # 3-layer EDA: IBTrACS CSV, ERA5 NetCDF, HDF5 masks
├── results/
│   ├── figures/                           # Training loss & VRAM plots
│   │   ├── UTAE_loss_plot.png
│   │   └── RAM_UTAE_plot.png
│   └── logs/                              # Raw 30-epoch training logs
│       ├── UTAE.txt
│       └── RAM_UTAE.txt
├── scripts/
│   ├── inspect_era5.py                    # Inspect NetCDF dimensions and variables
│   ├── verify_setup.py                    # Zero-data model & environment smoke test
│   ├── visualize_loss.py                  # Plot train/valid loss curve from log file
│   └── visualize_ram.py                   # Plot GPU VRAM usage from log file
├── src/
│   ├── data/
│   │   ├── download_era5.py               # Copernicus CDS API downloader (reads keys from .env)
│   │   ├── generate_storm_labels.py       # Generate Gaussian storm masks -> HDF5 (T=5)
│   │   ├── preprocess_ibtracs.py          # Clean IBTrACS, 3h interpolation, kinematics & QC report
│   │   └── spatiotemporal_pipeline.py     # Align ERA5 + IBTrACS into spatiotemporal HDF5
│   └── models/
│       └── utae.py                        # UTAE, LTAE2d, HeatmapLoss, Dataset, train & eval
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
| **Python** | `3.11.9` (`3.10`–`3.11` compatible) | Do not rely on untested Python `3.13+` wheels for `netCDF4` |
| **Deep Learning** | `torch>=2.1.0` (tested `2.11.0+cpu`) | CUDA GPU optional for inference, recommended for full training |
| **Data & Geo Stack** | `numpy`, `pandas`, `xarray`, `netCDF4`, `h5py`, `opencv-python` | Installed via `requirements.txt` |
| **Web Demo UI** | `streamlit>=1.35.0`, `folium>=0.16.0`, `streamlit-folium>=0.20.0` | Runs locally on port `8501` |
| **AI Model File** | `models/utae_era5_ibtracs.pt` (`346 KB`) | Included in repository |
| **Hardware (Demo / Verify)** | CPU 4 cores, RAM 8 GB, ~200 MB free disk | Sufficient for `verify_setup.py` and `app/app.py` |
| **Hardware (Full Training)** | RAM 16 GB, NVIDIA GPU with >= 8 GB VRAM (~7.6 GiB used), ~2 GB free disk | Required when training on full 2021–2024 ERA5 NetCDF files |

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

### 5. (Optional) Obtain heavy raw datasets for full training / notebooks

Heavy raw datasets (~1.6 GB total) are intentionally excluded from Git. You do **not** need them to run `scripts/verify_setup.py`, `app/app.py`, or the log visualization scripts.

To run full training (`src/models/utae.py`) or `notebooks/demo.ipynb`:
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
- `models/utae_era5_ibtracs.pt` exists (`346,247` bytes)
- `data/sample/ibtracs_wp_clean_core_2021_2024.csv` exists

---

## 4. Configuration (`.env`)

Create `.env` from `.env.example`. **Never commit `.env` or real API keys to Git.**

| Variable | Default / Example | Description |
|---|---|---|
| `CDS_API_URL` | `https://cds.climate.copernicus.eu/api` | Copernicus Climate Data Store API endpoint |
| `CDS_API_KEY` | `your_cds_api_key_here` | Personal CDS API token (required only for `src/data/download_era5.py`) |
| `ERA5_DIR` | `data/raw/ERA5_Data` | Directory containing `surface_YYYY.nc` and `pressure_YYYY.nc` |
| `IBTRACS_RAW_CSV` | `data/raw/ibtracs.WP.list.v04r01.csv` | Path to raw NOAA IBTrACS Western Pacific CSV |
| `IBTRACS_CLEAN_CSV` | `data/sample/ibtracs_wp_clean_core_2021_2024.csv` | Path to cleaned IBTrACS CSV used by `app/app.py` |
| `LABEL_H5_PATH` | `data/processed/SCS_Typhoon_Dataset_T5.h5` | Output path for HDF5 Gaussian mask sequences |
| `MODEL_PATH` | `models/utae_era5_ibtracs.pt` | Path to the PyTorch U-TAE checkpoint file |
| `CONFIDENCE_THRESHOLD` | `0.50` | Peak heatmap probability threshold (`>= 0.50` = `OK`, `< 0.50` = `UNCERTAIN`) |
| `EPOCHS` | `5` | Default training epochs for `src/models/utae.py` |
| `BATCH_SIZE` | `2` | Default training batch size |
| `LEARNING_RATE` | `0.0001` | AdamW learning rate |

---

## 5. Run & Verify

Run all commands from the **repository root directory** with `.venv` activated.

### A. Quick Model & Environment Verification (No Raw Data Needed)

```bash
python scripts/verify_setup.py
```

**Expected output:**
```json
{
  "status": "ok",
  "model_version": "utae_era5_ibtracs_v1.0",
  "checkpoint": "models/utae_era5_ibtracs.pt",
  "device": "cpu",
  "parameters": 84198,
  "input_shape": [1, 5, 20, 64, 64],
  "output_shape": [1, 6, 64, 64],
  "inference_latency_ms": 166.41,
  "confidence_threshold": 0.5,
  "sample_csv_ready": true,
  "sample_forecast_preview": [
    {
      "lead_time": "+6h",
      "lat": 0.0,
      "lon": 125.0,
      "peak_prob": 0.0086,
      "flag": "UNCERTAIN"
    }
  ],
  "mean_peak_probability": 0.0319
}
```
> Note: On synthetic Gaussian noise input, peak probabilities stay low (`< 0.50`), so every step is expectedly flagged `UNCERTAIN`. Latency varies slightly by CPU/GPU (`~100–300 ms` on CPU).

### B. Launch the Interactive Typhoon Forecast Demo (Streamlit)

```bash
streamlit run app/app.py
```

**Expected output:**
```text
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open `http://localhost:8501` in your browser. You should see the interactive Folium map centered on **Typhoon YAGI (2024)** with past (`T=5`), ground-truth future, and predicted trajectories.

### C. Regenerate Training Loss & VRAM Plots

```bash
python scripts/visualize_loss.py results/logs/UTAE.txt -o results/figures/UTAE_loss_plot.png
python scripts/visualize_ram.py results/logs/RAM_UTAE.txt -o results/figures/RAM_UTAE_plot.png
```

**Expected output:**
```text
Plot saved successfully to results/figures/UTAE_loss_plot.png
Plot saved successfully to results/figures/RAM_UTAE_plot.png
```

---

## 6. Usage

### Interactive Web Demo (`app/app.py`)

1. Start the app with `streamlit run app/app.py` and open `http://localhost:8501`.
2. In the left sidebar, select any 2024 Western Pacific storm (defaults to **YAGI**).
3. Drag the **Index slider** to choose the current forecast timestamp (requires at least `T=5` past records).
4. Inspect the map legend and coordinate table:
   - **Solid black line**: Observed past track (`T=5`)
   - **Dashed black line**: Actual future trajectory (Ground Truth)
   - **Solid red line**: Forecast trajectory with timestamp markers

### Data & Training CLI Pipelines (Requires Raw Data in `data/raw/`)

Run from the repository root:

```bash
# 1. Clean raw IBTrACS CSV -> 3h interpolated tracks + QC report
python src/data/preprocess_ibtracs.py

# 2. Generate Gaussian storm-mask HDF5 sequences (T=5)
python src/data/generate_storm_labels.py

# 3. Inspect a downloaded ERA5 NetCDF file
python scripts/inspect_era5.py data/raw/ERA5_Data/pressure_2021.nc

# 4. Train UTAE/LTAE on ERA5 + IBTrACS and save checkpoint
python -m src.models.utae --epochs 30 --batch-size 2 --lr 1e-4
```

### Jupyter Notebooks

Launch Jupyter from the repository root:

```bash
jupyter notebook notebooks/
```

| Notebook | Purpose | Data Required |
|---|---|---|
| `notebooks/demo.ipynb` | End-to-end ERA5 + IBTrACS loading, U-TAE inference, per-step Haversine error table, heatmap & trajectory plots | Raw ERA5 + IBTrACS + `models/utae_era5_ibtracs.pt` |
| `notebooks/evaluate_model_metrics.ipynb` | Computes MAE (lat/lon), RMSE, Haversine distance error by lead step, and error distribution histograms on 2024 storms | Included `data/sample/ibtracs_wp_clean_core_2021_2024.csv` |
| `notebooks/visualize_typhoon_dataset.ipynb` | Visualizes all 3 data layers (IBTrACS tracks, ERA5 MSLP/wind/RH overlays, HDF5 mask sequences) | Raw ERA5 + IBTrACS + `SCS_Typhoon_Dataset_T5.h5` |
| `notebooks/label.ipynb` | Demonstrates Gaussian storm-mask rendering for Typhoon YAGI (`2024-09-09 12:00 UTC`) | Raw IBTrACS CSV |

---

## 7. AI Model

### Model Specification

| Field | Specification |
|---|---|
| **Model Name / Version** | `utae_era5_ibtracs.pt` (`utae_era5_ibtracs_v1.0`) |
| **Architecture** | `UTAE` = 2-layer Conv2d Spatial Encoder (`20 -> 64`) + `LTAE2d` (4-head Multi-Head Temporal Attention + LayerNorm + Temporal Mean Pooling) + Conv2d Heatmap Decoder (`64 -> 32 -> 6`) |
| **Parameters / Size** | `84,198` trainable parameters / `346 KB` (`.pt` state dict) |
| **Task** | Multi-step spatiotemporal typhoon center heatmap prediction (`+6h` to `+36h`, 6 steps) |
| **Spatial Domain** | South China Sea bounding box: Latitude `0.0°N–25.0°N`, Longitude `100.0°E–125.0°E` |
| **Input Tensor** | Shape `(B, 5, 20, 64, 64)` (`float32`, per-channel z-score standardized): `5` consecutive 6-hour steps (`30h` window), `20` ERA5 channels (`5` surface: `msl`, `sst`, `u10`, `v10`, `tcwv`; `5` pressure variables: `r`, `vo`, `u`, `v`, `z` at `850`, `500`, `200 hPa`), resized to `64×64` |
| **Output Tensor** | Logits `(B, 6, 64, 64)` -> Sigmoid probability heatmaps -> decoded via `argmax` into 6 `(lat, lon)` storm centers (`+6h, +12h, +18h, +24h, +30h, +36h`) |
| **Loss Function** | `HeatmapLoss` = `BCEWithLogitsLoss(pos_weight=20.0) + 0.5 * SoftDiceLoss` against Gaussian target heatmaps (`sigma = 2.0` pixels) |
| **Confidence Threshold** | `peak_prob >= 0.50` -> `OK`; `peak_prob < 0.50` -> `UNCERTAIN` (flag for manual meteorologist review) |

### Training Convergence & Evaluation Evidence

- **Dataset split (`src/models/utae.py` / `notebooks/demo.ipynb`)**: `870` filtered IBTrACS observations (2021–2024, June–December, non-ET storms inside `0°–25°N, 100°–125°E`) -> `422` continuous 11-step (`5` input + `6` target) sequences split 80/20 (`338` train / `84` validation, seed `42`).
- **30-Epoch Training Log (`results/logs/UTAE.txt` & `RAM_UTAE.txt`)**:
  - Train Loss: `1.9198` (Epoch 1) -> `0.8231` (Epoch 30)
  - Validation Loss: `1.3240` (Epoch 1) -> `0.7736` (Epoch 30)
  - GPU VRAM Footprint: `7,321–7,649 MiB` (`~7.4 GiB` steady state)

| Training & Validation Loss (30 Epochs) | GPU VRAM Usage (30 Epochs) |
|---|---|
| ![UTAE Loss Curve](results/figures/UTAE_loss_plot.png) | ![UTAE VRAM Usage](results/figures/RAM_UTAE_plot.png) |

- **Checkpoint Validation Metrics (`models/utae_era5_ibtracs.pt`, evaluated in `notebooks/demo.ipynb` on 84 validation windows)**:

| Lead Time | Mean Haversine Error (km) | Median Error (km) | Min Error (km) | Max Error (km) |
|---|---:|---:|---:|---:|
| **+6h** | `182.62` | `72.91` | `7.39` | `1,774.76` |
| **+12h** | `228.93` | `101.37` | `4.79` | `1,732.27` |
| **+18h** | `271.18` | `165.76` | `6.62` | `1,642.40` |
| **+24h** | `323.36` | `197.95` | `38.27` | `1,684.38` |
| **+30h** | `325.07` | `235.01` | `25.73` | `1,478.73` |
| **+36h** | `350.61` | `267.46` | `32.92` | `1,392.70` |
| **Overall (all 6 steps)** | **`280.29`** | **`161.74`** | — | — |

### Known Limitations

1. **Grid discretization error**: Downsampling a `25° × 25°` region to `64 × 64` pixels yields ~`0.397°` (~`44 km`) per pixel, creating a spatial resolution floor when extracting centers via discrete `argmax`.
2. **Small sample size & random window split**: The 2021–2024 South China Sea subset yields `422` continuous sequences; `random_split` in `src/models/utae.py` splits windows randomly rather than strictly by storm ID / year, which should be upgraded to storm-grouped temporal splits before operational use.
3. **Streamlit demo uses simulated forecast drift**: `app/app.py` and `notebooks/evaluate_model_metrics.ipynb` run in lightweight simulation mode on 2024 IBTrACS tracks so the UI works without 1.5 GB of ERA5 NetCDF files; live ERA5-backed inference is provided in `notebooks/demo.ipynb` and `src/models/utae.py`.
4. **Single-storm argmax assumption**: `heatmap_to_center()` extracts a single global maximum per frame and does not separate multiple simultaneous typhoons inside the bounding box.
5. **Not for operational warning**: This is an academic research prototype and must not replace official forecasts from NCHMF, JMA, or JTWC.

---

## 8. Troubleshooting

| Error / Symptom | Possible Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` (or `streamlit`, `xarray`) | Virtual environment is not activated or dependencies not installed | Activate `.venv` and run `pip install -r requirements.txt` |
| `FileNotFoundError: Model checkpoint not found` | Wrong working directory or invalid `MODEL_PATH` in `.env` | Run commands from repository root and verify `models/utae_era5_ibtracs.pt` exists |
| `RuntimeError: Missing CDS_API_KEY environment variable` | `.env` not created or `CDS_API_KEY` left empty | Copy `.env.example` to `.env` and add your Copernicus CDS API key |
| `FileNotFoundError: Can not find ERA5 surface_*.nc and pressure_*.nc files` | Heavy ERA5 files have not been downloaded yet | Run `python src/data/download_era5.py` or place `.nc` files under `data/raw/ERA5_Data/` |
| `Port 8501 is already in use` (Streamlit) | Another Streamlit instance is running | Run `streamlit run app/app.py --server.port 8502` or close the previous process |
| `CUDA out of memory` during training | GPU VRAM < 8 GB or `BATCH_SIZE` too large | Set `BATCH_SIZE=1` in `.env` or pass `--batch-size 1` |
| `ImportError` / `netCDF4` engine error in `xarray` | Missing `netCDF4` backend or non-ASCII characters in Windows folder path | Install `pip install netCDF4 h5py` and clone the repo into an ASCII-only path (e.g., `D:\typhoon-utae`) |

---

## 9. Maintainers & Version History

- **Author / Maintainer**: Group 3 — Time Series Project (`@maihwng`, `maithithuhuongxv@gmail.com`)
- **Repository**: [github.com/maihwng/typhoon-trajectory-prediction-utae](https://github.com/maihwng/typhoon-trajectory-prediction-utae)
- **Version**: `v1.0.0`
- **Last Updated**: `2026-12-13`
