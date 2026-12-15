"""Interactive Streamlit + Folium demo displaying REAL U-TAE v2.0 2024 forecasts."""

import os
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from folium import DivIcon
from streamlit_folium import st_folium

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# =========================
# CONFIG
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRED_CSV_PATH = Path(
    os.getenv("TEST_PRED_CSV", PROJECT_ROOT / "data" / "sample" / "test_2024_predictions.csv")
)

st.set_page_config(page_title="Typhoon Trajectory Forecast (U-TAE v2.0)", layout="wide")


# =========================
# LOAD REAL 2024 PREDICTIONS
# =========================
@st.cache_data
def load_predictions(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["init_time"] = pd.to_datetime(df["init_time"])
    df["target_time"] = pd.to_datetime(df["target_time"])
    df = df.sort_values(["storm_id", "init_time", "lead_step"]).reset_index(drop=True)
    return df


if not PRED_CSV_PATH.exists():
    st.error(
        f"Prediction file not found: `{PRED_CSV_PATH}`. "
        "Run `python -m src.models.utae` to generate real 2024 test predictions."
    )
    st.stop()

df = load_predictions(str(PRED_CSV_PATH))
model_version = str(df["model_version"].iloc[0]) if "model_version" in df.columns else "utae_era5_ibtracs_v2.0"


# =========================
# SIDEBAR CONTROLS
# =========================
st.sidebar.title("Typhoon Forecast Controls")
st.sidebar.caption(f"Model: `{model_version}` (Held-out 2024 Test Set)")

storm_labels = (
    df[["storm_id", "storm_name"]]
    .drop_duplicates()
    .assign(label=lambda d: d["storm_name"] + " (" + d["storm_id"] + ")")
)
labels_list = storm_labels["label"].tolist()
yagi_matches = [i for i, lbl in enumerate(labels_list) if lbl.startswith("YAGI ")]
default_storm_idx = yagi_matches[0] if yagi_matches else 0

selected_label = st.sidebar.selectbox("Select 2024 Typhoon (South China Sea)", labels_list, index=default_storm_idx)
selected_sid = storm_labels.loc[storm_labels["label"] == selected_label, "storm_id"].iloc[0]
selected_name = storm_labels.loc[storm_labels["label"] == selected_label, "storm_name"].iloc[0]

storm_df = df[df["storm_id"] == selected_sid].copy()
init_times = sorted(storm_df["init_time"].unique())

if len(init_times) == 1:
    selected_init_idx = 0
else:
    selected_init_idx = st.sidebar.slider(
        "Forecast Initialization Window (UTC)",
        min_value=0,
        max_value=len(init_times) - 1,
        value=min(len(init_times) // 2, len(init_times) - 1),
    )

selected_init_time = pd.Timestamp(init_times[selected_init_idx])
show_persistence = st.sidebar.checkbox("Show Persistence Baseline", value=True)
show_labels = st.sidebar.checkbox("Show Timestamp Labels", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Init Time (T0):** {selected_init_time.strftime('%Y-%m-%d %H:%M UTC')}")
st.sidebar.markdown(f"**Available Windows:** {len(init_times)}")
st.sidebar.markdown("**Forecast Horizon:** +6h to +36h (6 steps)")

# Extract window slice (6 forecast steps)
win_df = storm_df[storm_df["init_time"] == selected_init_time].sort_values("lead_step").reset_index(drop=True)

past_times = [pd.Timestamp(t) for t in win_df["past_times"].iloc[0].split("|")]
past_lats = [float(v) for v in win_df["past_lats"].iloc[0].split("|")]
past_lons = [float(v) for v in win_df["past_lons"].iloc[0].split("|")]

curr_lat = float(win_df["init_lat"].iloc[0])
curr_lon = float(win_df["init_lon"].iloc[0])

# =========================
# HEADER & METRIC CARDS
# =========================
st.title(f"Typhoon Trajectory Forecast: {selected_name} (2024 Test Set)")
st.markdown(
    f"Real inference outputs from **{model_version}** trained on 2021–2023 ERA5 + IBTrACS data "
    "and evaluated on the held-out 2024 season (no simulated/mock predictions)."
)

win_utae_mean = float(win_df["utae_error_km"].mean())
win_pers_mean = float(win_df["persistence_error_km"].mean())
win_diff = win_pers_mean - win_utae_mean
err_24h = float(win_df.loc[win_df["lead_hours"] == 24, "utae_error_km"].iloc[0])
err_36h = float(win_df.loc[win_df["lead_hours"] == 36, "utae_error_km"].iloc[0])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Window Mean Error (U-TAE)", f"{win_utae_mean:.1f} km", f"{-win_diff:+.1f} km vs Baseline", delta_color="inverse")
m2.metric("Persistence Baseline Mean", f"{win_pers_mean:.1f} km")
m3.metric("+24h Error (U-TAE)", f"{err_24h:.1f} km")
m4.metric("+36h Error (U-TAE)", f"{err_36h:.1f} km")


# =========================
# FOLIUM MAP
# =========================
m = folium.Map(location=[curr_lat, curr_lon], zoom_start=6, tiles="OpenStreetMap")

# Add free backup basemap layers (no API key required)
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles &copy; Esri",
    name="Esri Topographic",
    overlay=False,
    control=True,
).add_to(m)
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles &copy; Esri",
    name="Esri Satellite",
    overlay=False,
    control=True,
).add_to(m)

# 1. Past Track (T=5)
past_coords = list(zip(past_lats, past_lons))
folium.PolyLine(past_coords, color="#111111", weight=3, opacity=0.9, tooltip="Observed Past Track (T=5)").add_to(m)

for idx_p, (t_pt, lat, lon) in enumerate(zip(past_times, past_lats, past_lons)):
    folium.CircleMarker(
        location=[lat, lon],
        radius=4,
        color="#111111",
        fill=True,
        fill_color="#111111",
        fill_opacity=1.0,
        tooltip=f"Past {t_pt.strftime('%d/%m %H:%M UTC')} ({lat:.2f}N, {lon:.2f}E)",
    ).add_to(m)
    if show_labels and idx_p == 0:
        folium.map.Marker(
            [lat + 0.35, lon],
            icon=DivIcon(
                icon_size=(110, 22),
                icon_anchor=(55, 11),
                html=(
                    '<div style="display:inline-block; background:rgba(255,255,255,0.88); '
                    'border:1px solid #333; border-radius:4px; padding:1px 5px; '
                    'font-size:8pt; color:#111; font-weight:bold; white-space:nowrap;">'
                    f'{t_pt.strftime("%d/%m %Hh")} (T-24h)</div>'
                ),
            ),
        ).add_to(m)

# 2. Ground Truth Future Track (+6h..+36h)
true_coords = [(curr_lat, curr_lon)] + list(zip(win_df["true_lat"], win_df["true_lon"]))
folium.PolyLine(true_coords, color="#1f77b4", weight=3, dash_array="6, 6", opacity=0.85, tooltip="IBTrACS Ground Truth").add_to(m)

for _, row in win_df.iterrows():
    folium.CircleMarker(
        location=[row["true_lat"], row["true_lon"]],
        radius=4,
        color="#1f77b4",
        fill=True,
        fill_color="white",
        fill_opacity=1.0,
        tooltip=(
            f"Ground Truth +{int(row['lead_hours'])}h "
            f"({row['target_time'].strftime('%d/%m %H:%M UTC')}): "
            f"{row['true_lat']:.2f}N, {row['true_lon']:.2f}E"
        ),
    ).add_to(m)

# 3. Persistence Baseline (Optional)
if show_persistence:
    pers_coords = [(curr_lat, curr_lon)] + list(zip(win_df["persistence_lat"], win_df["persistence_lon"]))
    folium.PolyLine(pers_coords, color="#ff7f0e", weight=2, dash_array="3, 6", opacity=0.8, tooltip="Persistence Baseline").add_to(m)
    for _, row in win_df.iterrows():
        folium.CircleMarker(
            location=[row["persistence_lat"], row["persistence_lon"]],
            radius=3,
            color="#ff7f0e",
            fill=True,
            fill_color="#ff7f0e",
            fill_opacity=0.8,
            tooltip=f"Persistence +{int(row['lead_hours'])}h | Error: {row['persistence_error_km']:.1f} km",
        ).add_to(m)

# 4. Real U-TAE v2.0 Predicted Track
pred_coords = [(curr_lat, curr_lon)] + list(zip(win_df["pred_lat"], win_df["pred_lon"]))
folium.PolyLine(pred_coords, color="#d62728", weight=3, opacity=0.95, tooltip="U-TAE v2.0 Forecast").add_to(m)

for _, row in win_df.iterrows():
    lead_h = int(row["lead_hours"])
    folium.CircleMarker(
        location=[row["pred_lat"], row["pred_lon"]],
        radius=4.5,
        color="#d62728",
        fill=True,
        fill_color="#d62728",
        fill_opacity=1.0,
        tooltip=(
            f"U-TAE +{lead_h}h ({row['target_time'].strftime('%d/%m %H:%M UTC')}) | "
            f"Pred: ({row['pred_lat']:.2f}N, {row['pred_lon']:.2f}E) | "
            f"Error: {row['utae_error_km']:.1f} km"
        ),
    ).add_to(m)
    if show_labels and lead_h in (12, 24, 36):
        lat_offset = -0.45 if lead_h != 24 else 0.45
        folium.map.Marker(
            [row["pred_lat"] + lat_offset, row["pred_lon"]],
            icon=DivIcon(
                icon_size=(110, 22),
                icon_anchor=(55, 11),
                html=(
                    '<div style="display:inline-block; background:rgba(255,255,255,0.9); '
                    'border:1px solid #d62728; border-radius:4px; padding:1px 5px; '
                    'font-size:8pt; color:#b71c1c; font-weight:bold; white-space:nowrap;">'
                    f'+{lead_h}h ({row["utae_error_km"]:.0f}km)</div>'
                ),
            ),
        ).add_to(m)

# 5. Forecast Initialization Marker (T0)
folium.Marker(
    location=[curr_lat, curr_lon],
    icon=folium.Icon(color="red", icon="info-sign"),
    tooltip=f"Init Point T0: {selected_init_time.strftime('%Y-%m-%d %H:%M UTC')}",
).add_to(m)

# Fit bounds cleanly around all displayed points with padding
all_pts = past_coords + true_coords + pred_coords
if show_persistence:
    all_pts = all_pts + pers_coords
min_lat = min(p[0] for p in all_pts) - 2.0
max_lat = max(p[0] for p in all_pts) + 2.0
min_lon = min(p[1] for p in all_pts) - 2.5
max_lon = max(p[1] for p in all_pts) + 2.5
m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])
folium.LayerControl().add_to(m)

st_folium(m, width=1200, height=620)


# =========================
# LEGEND & FORECAST TABLE
# =========================
col1, col2 = st.columns([1, 2.5])

with col1:
    st.subheader("Legend")
    st.markdown("- **Solid Black:** Observed Past Track (`T=5`, 30h)")
    st.markdown("- **Dashed Blue:** IBTrACS Ground Truth (`+6h..+36h`)")
    st.markdown("- **Solid Red:** Real U-TAE v2.0 Forecast (`+6h..+36h`)")
    st.markdown("- **Dotted Orange:** Persistence Baseline")

with col2:
    st.subheader("Forecast Error Table (Real U-TAE v2.0 Output)")
    table_df = win_df[
        [
            "lead_hours",
            "target_time",
            "true_lat",
            "true_lon",
            "pred_lat",
            "pred_lon",
            "utae_error_km",
            "persistence_error_km",
        ]
    ].copy()
    table_df["target_time"] = table_df["target_time"].dt.strftime("%Y-%m-%d %H:%M")
    table_df.columns = [
        "Lead (h)",
        "Target Time (UTC)",
        "True Lat",
        "True Lon",
        "U-TAE Lat",
        "U-TAE Lon",
        "U-TAE Err (km)",
        "Persistence Err (km)",
    ]
    st.dataframe(table_df, hide_index=True, use_container_width=True)
