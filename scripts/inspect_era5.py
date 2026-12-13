import argparse
import os
from pathlib import Path
import xarray as xr

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ERA5_FILE = (
    Path(os.getenv("ERA5_DIR", PROJECT_ROOT / "data" / "raw" / "ERA5_Data"))
    / "pressure_2021.nc"
)


def main():
    parser = argparse.ArgumentParser(description="Inspect an ERA5 NetCDF file structure.")
    parser.add_argument(
        "nc_path",
        nargs="?",
        default=str(DEFAULT_ERA5_FILE),
        help="Path to a NetCDF (.nc) file (default: data/raw/ERA5_Data/pressure_2021.nc)",
    )
    args = parser.parse_args()
    nc_path = Path(args.nc_path)
    if not nc_path.exists():
        raise FileNotFoundError(
            f"ERA5 NetCDF file not found: {nc_path}. "
            "Download ERA5 data via `python src/data/download_era5.py` first."
        )
    try:
        rel_path = os.path.relpath(nc_path)
    except ValueError:
        rel_path = str(nc_path)
    ds = xr.open_dataset(rel_path, engine="netcdf4")
    print(ds)


if __name__ == "__main__":
    main()
