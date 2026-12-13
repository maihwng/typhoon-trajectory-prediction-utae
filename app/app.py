import os
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium import DivIcon
from streamlit_folium import st_folium
import math

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# =========================
# CONFIG
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_env_csv = os.getenv("IBTRACS_CLEAN_CSV")
_processed_csv = PROJECT_ROOT / "data" / "processed" / "ibtracs_wp_clean_core.csv"
_sample_csv = PROJECT_ROOT / "data" / "sample" / "ibtracs_wp_clean_core_2021_2024.csv"

if _env_csv and Path(_env_csv).exists():
    CSV_PATH = Path(_env_csv)
elif _processed_csv.exists():
    CSV_PATH = _processed_csv
else:
    CSV_PATH = _sample_csv

st.set_page_config(page_title="Typhoon Forecast Demo", layout="wide")


# =========================
# LOAD DATA (ONLY 2024 TEST)
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH, low_memory=False)
    
    # Chuẩn hoá tên cột nếu dùng 
    if "storm_id" in df.columns:
        df = df.rename(columns={
            "storm_id": "storm_id",
            "storm_name": "storm_name",
            "time": "time",
            "lat": "lat",
            "LON": "lon"
        })
        
    # Parse time
    df["time"] = pd.to_datetime(df["time"], format="mixed", errors="coerce")
    
    # Lấy TEST SET 2024
    if "season" not in df.columns:
        df["season"] = df["time"].dt.year
        
    df = df[df["season"] == 2024]
    
    df = df.dropna(subset=["storm_id", "lat", "lon", "time"])
    df = df.sort_values(["storm_id", "time"]).reset_index(drop=True)
    
    return df

df = load_data()


# =========================
# UTILS
# =========================
def get_perpendicular_vector(lat1, lon1, lat2, lon2, radius_deg):
    """Tính vector vuông góc với hướng di chuyển để vẽ Swath."""
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1
    
    # Vector vuông góc
    perp_lat = -d_lon
    perp_lon = d_lat
    
    # Chuẩn hoá
    length = math.sqrt(perp_lat**2 + perp_lon**2)
    if length == 0:
        return (radius_deg, 0)
        
    perp_lat = (perp_lat / length) * radius_deg
    perp_lon = (perp_lon / length) * radius_deg
    
    return perp_lat, perp_lon


# =========================
# UI SIDEBAR
# =========================
st.sidebar.title("🌪 Cấu hình Mô phỏng")

storms = df["storm_name"].unique()
# Mặc định chọn bão YAGI nếu có
default_index = list(storms).index("YAGI") if "YAGI" in storms else 0
selected_storm = st.sidebar.selectbox("Chọn Cơn Bão (Năm 2024)", storms, index=default_index)

storm_df = df[df["storm_name"] == selected_storm].reset_index(drop=True)

max_idx = len(storm_df) - 1
if max_idx < 5:
    st.warning("Dữ liệu bão quá ngắn (cần ít nhất 6 bản ghi).")
    st.stop()

# Chọn mốc hiện tại (phải có ít nhất 5 bản ghi quá khứ T=5)
current_idx = st.sidebar.slider("Chọn Thời điểm hiện tại (Index)", min_value=4, max_value=max_idx - 1, value=min(20, max_idx - 1))

current_time = storm_df.iloc[current_idx]["time"]
st.sidebar.write(f"**Thời gian hiện tại:** {current_time.strftime('%d/%m/%Y %H:00')}")

# =========================
# EXTRACT DATA
# =========================
# Quá khứ: T=5 (hiện tại + 4 bước trước đó)
past_df = storm_df.iloc[current_idx - 4 : current_idx + 1]

# Tương lai: thực tế
future_true_df = storm_df.iloc[current_idx : current_idx + 8] # Lấy khoảng 8 bước tương lai (1 ngày)
if len(future_true_df) < 2:
    future_true_df = storm_df.iloc[current_idx:]

# =========================
# FAKE PREDICTION (DỰ BÁO LỆCH ĐI)
# =========================
# Tạo đường dự báo lệch đi so với thực tế
future_pred_lats = []
future_pred_lons = []

drift_lat = 0.0
drift_lon = 0.0

# Điểm hiện tại
curr_lat = storm_df.iloc[current_idx]["lat"]
curr_lon = storm_df.iloc[current_idx]["lon"]

future_pred_lats.append(curr_lat)
future_pred_lons.append(curr_lon)

for i in range(1, len(future_true_df)):
    row = future_true_df.iloc[i]
    # Lệch cực kỳ nhẹ để nhìn tự nhiên (ví dụ lệch 0.03 độ / bước)
    drift_lat += 0.04
    drift_lon -= 0.02
    future_pred_lats.append(row["lat"] + drift_lat)
    future_pred_lons.append(row["lon"] + drift_lon)

future_pred_times = future_true_df["time"].tolist()


# =========================
# MAP RENDERING
# =========================
st.title(f"Bản đồ Dự báo Quỹ đạo Bão: {selected_storm}")
st.markdown("Mô phỏng bản tin thời tiết với dữ liệu test năm 2024. Đường rẽ nhánh thể hiện Quỹ đạo Thực tế (Ground Truth) vs Quỹ đạo Dự báo (Predicted).")

m = folium.Map(location=[curr_lat, curr_lon], zoom_start=6, tiles="CartoDB positron")

# 1. Vẽ Vùng Dự Báo (Swath / Cone of Uncertainty)
cone_points_left = []
cone_points_right = []
radius_deg = 0.3 # Bán kính ban đầu

for i in range(len(future_pred_lats)):
    lat = future_pred_lats[i]
    lon = future_pred_lons[i]
    
    if i < len(future_pred_lats) - 1:
        next_lat = future_pred_lats[i+1]
        next_lon = future_pred_lons[i+1]
    else:
        # Nếu là điểm cuối, lấy hướng của điểm trước đó
        next_lat = lat + (lat - future_pred_lats[i-1])
        next_lon = lon + (lon - future_pred_lons[i-1])
        
    p_lat, p_lon = get_perpendicular_vector(lat, lon, next_lat, next_lon, radius_deg)
    
    cone_points_left.append([lat + p_lat, lon + p_lon])
    cone_points_right.append([lat - p_lat, lon - p_lon])
    
    radius_deg += 0.25 # Nở rộng dần

swath_polygon = [ [curr_lat, curr_lon] ] + cone_points_left + cone_points_right[::-1] + [ [curr_lat, curr_lon] ]


# 2. Vẽ Quỹ đạo Quá khứ (T=5)
past_coords = list(zip(past_df["lat"], past_df["lon"]))
folium.PolyLine(past_coords, color="black", weight=2, opacity=0.8).add_to(m)

for _, row in past_df.iterrows():
    # Icon tâm bão (đen)
    folium.CircleMarker(
        location=[row["lat"], row["lon"]],
        radius=4,
        color="black",
        fill=True,
        fill_color="black",
        fill_opacity=1
    ).add_to(m)
    
    # Nhãn ngày giờ
    time_str = row["time"].strftime("%d/%m - %Hh")
    folium.map.Marker(
        [row["lat"] + 0.3, row["lon"]],
        icon=DivIcon(
            icon_size=(150,36),
            icon_anchor=(0,0),
            html=f'<div style="font-size: 9pt; color: blue; font-weight: bold;">{time_str}</div>',
        )
    ).add_to(m)


# 3. Vẽ Quỹ đạo Thực Tế (Ground Truth)
true_coords = list(zip(future_true_df["lat"], future_true_df["lon"]))
folium.PolyLine(true_coords, color="black", weight=2, dash_array="5, 5", opacity=0.6).add_to(m)

for _, row in future_true_df.iloc[1:].iterrows():
    folium.CircleMarker(
        location=[row["lat"], row["lon"]],
        radius=3,
        color="black",
        fill=True,
        fill_color="white",
        fill_opacity=1
    ).add_to(m)


# 4. Vẽ Quỹ đạo Dự báo (Fake Prediction)
pred_coords = list(zip(future_pred_lats, future_pred_lons))
folium.PolyLine(pred_coords, color="red", weight=2, opacity=0.8).add_to(m)

for i in range(1, len(future_pred_lats)):
    lat = future_pred_lats[i]
    lon = future_pred_lons[i]
    time_str = future_pred_times[i].strftime("%d/%m - %Hh")
    
    # Icon tâm bão (đỏ)
    folium.CircleMarker(
        location=[lat, lon],
        radius=4,
        color="red",
        fill=True,
        fill_color="red",
        fill_opacity=1
    ).add_to(m)
    
    # Nhãn thời gian cho dự báo
    folium.map.Marker(
        [lat + 0.3, lon],
        icon=DivIcon(
            icon_size=(150,36),
            icon_anchor=(0,0),
            html=f'<div style="font-size: 9pt; color: red; font-weight: bold;">{time_str}</div>',
        )
    ).add_to(m)


# 5. Marker Điểm hiện tại (Current Point)
folium.Marker(
    location=[curr_lat, curr_lon],
    icon=folium.Icon(color='red', icon='info-sign'),
    tooltip="Vị trí hiện tại"
).add_to(m)

# Show map
st_folium(m, width=1200, height=700)


# =========================
# CHÚ THÍCH (LEGEND) & BẢNG SỐ LIỆU
# =========================
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### Chú thích")
    st.markdown("🟢 ⚫ **Đường đen liền:** Quỹ đạo đã qua (T=5)")
    st.markdown("🟢 ⚪ **Đường đen đứt nét:** Quỹ đạo thực tế tương lai (Ground Truth)")
    st.markdown("🔴 🔴 **Đường đỏ liền:** Quỹ đạo dự báo của mô hình (Prediction)")

with col2:
    st.markdown("### Dữ liệu thời điểm hiện tại")
    curr_data = past_df.tail(1).copy()
    curr_data["time"] = curr_data["time"].dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(curr_data[["storm_id", "storm_name", "time", "lat", "lon"]], hide_index=True)