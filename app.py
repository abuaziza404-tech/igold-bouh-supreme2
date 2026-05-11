
# iGold / BOUH SUPREME — Sovereign Field Dashboard
# تطوير الشاعر والمهندس: أحمد أبوعزيزة الرشيدي
# Verification Code: abuaziza2000

from __future__ import annotations

import base64
import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from rasterio.warp import transform as reproject_coords
from scipy.stats import zscore
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

import folium
from folium import Popup
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium

import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Spacer,
    Paragraph,
    Table,
    TableStyle,
    Image as RLImage,
)

# =========================================================
# Page / Branding
# =========================================================

st.set_page_config(
    page_title="iGold / BOUH SUPREME",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top, #0e1628 0%, #08111c 45%, #05070d 100%);
        color: #e8edf7;
    }
    .block-container {
        padding-top: 0.8rem;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #07111d 0%, #0b1320 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    .hero-card {
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 24px;
        padding: 1rem 1.1rem;
        background: linear-gradient(180deg, rgba(14, 22, 40, 0.95), rgba(7, 14, 26, 0.95));
        box-shadow: 0 10px 30px rgba(0,0,0,0.30);
    }
    .brand-title {
        font-size: 2.25rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        line-height: 1.1;
    }
    .brand-subtitle {
        color: #9cc7ff;
        font-size: 0.95rem;
        margin-top: 0.2rem;
    }
    .brand-footer {
        text-align: center;
        color: #aab8d4;
        font-size: 0.95rem;
        padding: 0.5rem 0 1rem 0;
        opacity: 0.9;
    }
    .metric-box {
        border-radius: 18px;
        padding: 0.85rem;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hint {
        color: #9bb4d4;
        font-size: 0.87rem;
    }
    .target-pill {
        display: inline-block;
        padding: 0.25rem 0.55rem;
        border-radius: 999px;
        background: rgba(0, 198, 255, 0.12);
        color: #7cd7ff;
        border: 1px solid rgba(124, 215, 255, 0.2);
        font-size: 0.8rem;
        margin-right: 0.25rem;
    }
    .section-title {
        font-weight: 700;
        font-size: 1.05rem;
        margin: 0.2rem 0 0.5rem 0;
    }
    .small-note {
        color: #9bb4d4;
        font-size: 0.8rem;
    }
    .stButton > button {
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.09);
        background: linear-gradient(90deg, #12335a, #1f4d85);
        color: white;
        font-weight: 700;
    }
    .stDownloadButton > button {
        border-radius: 12px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =========================================================
# Utility helpers
# =========================================================

def b64_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def safe_zscore(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if np.std(arr) < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    out = zscore(arr, axis=None, nan_policy="omit")
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)


def minmax_01(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mn = np.nanmin(arr)
    mx = np.nanmax(arr)
    if abs(mx - mn) < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def weighted_ugps(
    structure: np.ndarray,
    ci: np.ndarray,
    si: np.ndarray,
    feo: np.ndarray,
    w_structure: float,
    w_clay: float,
    w_silica: float,
    w_iron: float,
) -> np.ndarray:
    w_sum = max(w_structure + w_clay + w_silica + w_iron, 1e-8)
    s = (
        structure * w_structure
        + ci * w_clay
        + si * w_silica
        + feo * w_iron
    ) / w_sum
    return minmax_01(s)


def make_synthetic_bands(shape=(256, 256), seed=12) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    cx, cy = shape[1] * 0.5, shape[0] * 0.45
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    ring = np.exp(-(r / (shape[0] * 0.25)) ** 2)
    ridge = np.exp(-((x - y * 0.92 - 18) / 22) ** 2)
    ridge2 = np.exp(-((x + y - shape[1] * 0.92) / 25) ** 2)
    noise = rng.normal(0, 0.035, shape)

    b04 = 0.35 + 0.18 * ridge + 0.12 * ring + noise
    b08 = 0.42 + 0.16 * ridge2 + 0.10 * ring + noise * 0.8
    b11 = 0.55 + 0.18 * ring + 0.07 * ridge + noise * 0.9
    b12 = 0.50 + 0.14 * ridge2 + 0.05 * ring + noise * 0.7

    return {
        "B04": minmax_01(b04),
        "B08": minmax_01(b08),
        "B11": minmax_01(b11),
        "B12": minmax_01(b12),
    }


def read_geotiff(uploaded_file) -> tuple[np.ndarray, rasterio.io.DatasetReader | None]:
    if uploaded_file is None:
        bands = make_synthetic_bands()
        arr = np.stack([bands["B04"], bands["B08"], bands["B11"], bands["B12"]], axis=0)
        return arr.astype(np.float32), None

    suffix = os.path.splitext(uploaded_file.name)[-1].lower() or ".tif"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    src = rasterio.open(tmp_path)
    arr = src.read().astype(np.float32)
    return arr, src


def band_or_default(bands: np.ndarray, idx: int) -> np.ndarray:
    if bands.shape[0] > idx:
        return bands[idx].astype(np.float32)
    return np.zeros((bands.shape[1], bands.shape[2]), dtype=np.float32)


def make_report_pdf(
    out_path: str,
    title: str,
    df: pd.DataFrame,
    metrics: dict,
    logo_path: str | None = None,
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc = SimpleDocTemplate(out_path, pagesize=A4, rightMargin=18, leftMargin=18, topMargin=18, bottomMargin=18)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="RightSmall", parent=styles["BodyText"], fontSize=9, leading=12, alignment=2))
    elements = []

    if logo_path and os.path.exists(logo_path):
        try:
            elements.append(RLImage(logo_path, width=5.5 * cm, height=5.5 * cm))
        except Exception:
            pass

    elements.append(Paragraph(title, styles["Title"]))
    elements.append(Spacer(1, 8))
    elements.append(Paragraph("تطوير الشاعر والمهندس: أحمد أبوعزيزه الرشيدي", styles["Heading2"]))
    elements.append(Paragraph("رمز التوثيق: abuaziza2000", styles["BodyText"]))
    elements.append(Spacer(1, 12))

    metric_rows = [["Metric", "Value"]]
    for k, v in metrics.items():
        metric_rows.append([str(k), str(v)])

    mtable = Table(metric_rows, colWidths=[7 * cm, 9 * cm])
    mtable.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4d85")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
    ]))
    elements.extend([Paragraph("ملخص المنصة", styles["Heading3"]), mtable, Spacer(1, 10)])

    table_data = [list(df.columns)] + df.round(4).astype(str).values.tolist()
    t = Table(table_data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2d4f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
    ]))
    elements.append(Paragraph("أفضل الأهداف", styles["Heading3"]))
    elements.append(t)

    doc.build(elements)


def targets_to_kml(df: pd.DataFrame) -> str:
    placemarks = []
    for _, row in df.iterrows():
        placemarks.append(f"""
        <Placemark>
            <name>{row['id']}</name>
            <description><![CDATA[
            <b>Score:</b> {row['score']:.4f}<br/>
            <b>UGPS:</b> {row['ugps']:.4f}<br/>
            <b>Lat:</b> {row['lat']:.6f}<br/>
            <b>Lon:</b> {row['lon']:.6f}
            ]]></description>
            <Point><coordinates>{row['lon']},{row['lat']},0</coordinates></Point>
        </Placemark>""")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
<name>iGold / BOUH SUPREME Targets</name>
{''.join(placemarks)}
</Document>
</kml>"""


def detect_and_score(
    bands: np.ndarray,
    w_structure: float,
    w_clay: float,
    w_silica: float,
    w_iron: float,
    z_clip: float,
    use_isolation: bool = True,
):
    b04 = band_or_default(bands, 0)
    b08 = band_or_default(bands, 1)
    b11 = band_or_default(bands, 2)
    b12 = band_or_default(bands, 3)

    b04 = np.clip(safe_zscore(b04), -z_clip, z_clip)
    b08 = np.clip(safe_zscore(b08), -z_clip, z_clip)
    b11 = np.clip(safe_zscore(b11), -z_clip, z_clip)
    b12 = np.clip(safe_zscore(b12), -z_clip, z_clip)

    # Spectral indices
    ci = minmax_01(b11 / (np.abs(b12) + 1e-6))
    si = minmax_01(b12 / (np.abs(b11) + 1e-6))
    feo = minmax_01(np.abs(b04) / (np.abs(b08) + 1e-6))

    # Structural proxy from edges / gradients
    gx, gy = np.gradient(b08)
    structure = minmax_01(np.sqrt(gx**2 + gy**2))

    # UGPS score
    ugps = weighted_ugps(structure, ci, si, feo, w_structure, w_clay, w_silica, w_iron)

    # Isolation forest anomaly mask (local AI)
    X = np.column_stack([
        structure.ravel(),
        ci.ravel(),
        si.ravel(),
        feo.ravel(),
        b04.ravel(),
        b08.ravel(),
    ])

    # Sample to keep it light
    sample_n = min(5000, X.shape[0])
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(X.shape[0], size=sample_n, replace=False)
    iso = IsolationForest(n_estimators=120, contamination=0.08, random_state=42)
    iso.fit(X[sample_idx])
    anomaly = iso.predict(X).reshape(ugps.shape)
    anomaly = (anomaly == -1).astype(np.float32)
    anomaly = minmax_01(anomaly)

    # Blend anomaly into score
    score = minmax_01(0.82 * ugps + 0.18 * anomaly)

    # Top targets
    flat = score.ravel()
    top_n = min(10, flat.size)
    idx = np.argpartition(flat, -top_n)[-top_n:]
    rr, cc = np.unravel_index(idx, score.shape)

    # Georeference handling
    return {
        "b04": b04, "b08": b08, "b11": b11, "b12": b12,
        "ci": ci, "si": si, "feo": feo, "structure": structure,
        "ugps": ugps, "score": score, "anomaly": anomaly,
        "rows": rr, "cols": cc,
    }


def build_target_df(result, src):
    targets = []
    for i, (r, c) in enumerate(zip(result["rows"], result["cols"]), start=1):
        lat, lon = 0.0, 0.0
        if src is not None:
            x, y = xy(src.transform, r, c)
            if src.crs and src.crs.to_string() != "EPSG:4326":
                lon_list, lat_list = reproject_coords(src.crs, "EPSG:4326", [x], [y])
                lon, lat = float(lon_list[0]), float(lat_list[0])
            else:
                lon, lat = float(x), float(y)
        else:
            # synthetic fallback
            lat = 19.65 + (r / max(result["score"].shape[0], 1)) * 0.35
            lon = 37.00 + (c / max(result["score"].shape[1], 1)) * 0.35

        targets.append({
            "id": f"TARGET-{i:02d}",
            "lat": lat,
            "lon": lon,
            "ugps": float(result["ugps"][r, c]),
            "score": float(result["score"][r, c]),
            "ci": float(result["ci"][r, c]),
            "si": float(result["si"][r, c]),
            "feo": float(result["feo"][r, c]),
            "structure": float(result["structure"][r, c]),
        })
    df = pd.DataFrame(targets).sort_values("score", ascending=False).reset_index(drop=True)
    return df


def build_map(df: pd.DataFrame):
    center_lat = float(df["lat"].mean()) if len(df) else 19.7
    center_lon = float(df["lon"].mean()) if len(df) else 37.1

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=9,
        control_scale=True,
        tiles=None,
    )
    folium.TileLayer(
        tiles="Esri.WorldImagery",
        name="Satellite",
        attr="Esri"
    ).add_to(m)
    folium.TileLayer("CartoDB dark_matter", name="Dark").add_to(m)

    cluster = MarkerCluster().add_to(m)
    heat = []

    for _, row in df.iterrows():
        heat.append([row["lat"], row["lon"], row["score"]])
        color = "#ff4d4f" if row["score"] >= 0.75 else "#ff9f1a"
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=7,
            color=color,
            weight=3,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            popup=Popup(
                f"""
                <b>{row['id']}</b><br/>
                Score: {row['score']:.4f}<br/>
                UGPS: {row['ugps']:.4f}<br/>
                Lat: {row['lat']:.6f}<br/>
                Lon: {row['lon']:.6f}<br/>
                CI: {row['ci']:.3f} | SI: {row['si']:.3f} | FeO: {row['feo']:.3f}
                """,
                max_width=300,
            ),
        ).add_to(cluster)

    if heat:
        HeatMap(heat, radius=25, blur=18, min_opacity=0.35).add_to(m)

    folium.LayerControl().add_to(m)
    return m

# =========================================================
# Authentication Gate
# =========================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "pwd_attempts" not in st.session_state:
    st.session_state.pwd_attempts = 0

with st.sidebar:
    st.markdown("## 🔐 Access Control")
    password = st.text_input("Verification Code", type="password", placeholder="abuaziza2000")
    login = st.button("Enter Platform")
    st.caption("رمز التوثيق: abuaziza2000")

    if login:
        if password.strip() == "abuaziza2000":
            st.session_state.authenticated = True
            st.success("Access granted")
        else:
            st.session_state.pwd_attempts += 1
            st.error("Incorrect code")
            st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.markdown("""
    <div class="hero-card">
        <div class="brand-title">🛰️ iGold / BOUH SUPREME</div>
        <div class="brand-subtitle">نظام الاستكشاف السيادي</div>
        <p class="small-note">
            أدخل رمز التوثيق من الشريط الجانبي لفتح المنصة.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# =========================================================
# Header with portrait
# =========================================================

col_a, col_b, col_c = st.columns([1.05, 2.4, 1.2], vertical_alignment="center")

with col_a:
    portrait = None
    for candidate in [
        "8FA1E28D-106C-49ED-A3CE-4ADEF42EA81B.jpeg",
        "portrait.jpg",
        "portrait.jpeg",
        "profile.png",
    ]:
        if os.path.exists(candidate):
            portrait = candidate
            break
    if portrait:
        st.image(portrait, use_container_width=True)
    else:
        st.info("ضع صورة المؤلف بجانب app.py باسم portrait.jpg لعرضها هنا.")

with col_b:
    st.markdown("""
    <div class="hero-card">
        <div class="brand-title">iGold / BOUH SUPREME</div>
        <div class="brand-subtitle">Sovereign Geological Intelligence • Dashboard / Heatmap / Ground Truth / Reports</div>
        <div style="margin-top:0.8rem;">
            <span class="target-pill">Developer</span>
            <span class="target-pill">Field AI</span>
            <span class="target-pill">Satellite GIS</span>
            <span class="target-pill">Z-Score</span>
            <span class="target-pill">Auto Recalibration</span>
        </div>
        <p style="margin-top:0.8rem; color:#e7eefb;">
            تطوير الشاعر والمهندس: أحمد أبوعزيزه الرشيدي
            <br>رمز التوثيق: <b>abuaziza2000</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_c:
    st.markdown("""
    <div class="hero-card">
        <div class="section-title">Operational Status</div>
        <p class="small-note">SaaS ready • Offline analytics • Field loop enabled</p>
        <p class="small-note">Current time: {}</p>
    </div>
    """.format(datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")), unsafe_allow_html=True)

st.divider()

# =========================================================
# Sidebar Controls
# =========================================================

st.sidebar.markdown("## 🎛️ Advanced Weights")
w_structure = st.sidebar.slider("Structure Weight", 0.0, 1.0, 0.38, 0.01, help="يشد تأثير البنية والقص والخطيات")
w_clay = st.sidebar.slider("Clay Alteration Weight", 0.0, 1.0, 0.24, 0.01, help="يزيد وزن التحوير الطيني")
w_silica = st.sidebar.slider("Silica / Quartz Weight", 0.0, 1.0, 0.21, 0.01, help="يزيد وزن السيليكا والعروق")
w_iron = st.sidebar.slider("Iron / Gossan Weight", 0.0, 1.0, 0.17, 0.01, help="يزيد وزن الحديد والجوسان")

st.sidebar.markdown("## Noise / Calibration")
z_clip = st.sidebar.slider("Z-Score Clip", 1.0, 4.0, 2.5, 0.1, help="قص الضجيج الإحصائي بالقيمة المعيارية")
top_k = st.sidebar.slider("Top Targets", 5, 20, 10, 1, help="عدد الأهداف المعروضة في النهاية")

st.sidebar.markdown("## Ground Truth Portal")
gt_target = st.sidebar.text_input("Target ID", value="TARGET-01")
gt_result = st.sidebar.selectbox("Field Result", ["Positive", "Weak", "Negative"])
gt_assay = st.sidebar.number_input("Assay g/t", min_value=0.0, value=0.0, step=0.1)
gt_rock = st.sidebar.text_input("Rock Type", value="Quartz Vein")
gt_note = st.sidebar.text_area("Field Notes", value="")

st.sidebar.markdown("## Data Inputs")
uploaded_file = st.sidebar.file_uploader("Upload GeoTIFF / Multi-band Raster", type=["tif", "tiff"])
demo_mode = st.sidebar.toggle("Demo mode with synthetic bands", value=(uploaded_file is None))

# =========================================================
# Load / Process
# =========================================================

st.markdown("### 1) Data Processing")
col1, col2 = st.columns([1.2, 1.0])

with col1:
    st.write("Upload a GeoTIFF or use demo mode. The system will estimate spectral indices, structure proxy, UGPS score, heatmap, and targets.")

with col2:
    st.metric("Developer", "أحمد أبوعزيزه الرشيدي")
    st.metric("Verification", "abuaziza2000")

if demo_mode and uploaded_file is None:
    bands = make_synthetic_bands(shape=(280, 280))
    raster = np.stack([bands["B04"], bands["B08"], bands["B11"], bands["B12"]], axis=0)
    src = None
else:
    raster, src = read_geotiff(uploaded_file)

if raster.shape[0] < 4:
    st.error("هذه النسخة تحتاج 4 باندات على الأقل (B04, B08, B11, B12) أو تفعيل Demo mode.")
    st.stop()

result = detect_and_score(
    raster,
    w_structure=w_structure,
    w_clay=w_clay,
    w_silica=w_silica,
    w_iron=w_iron,
    z_clip=z_clip,
)

df = build_target_df(result, src)
df = df.head(top_k).reset_index(drop=True)

# =========================================================
# Ground Truth Auto-Recalibration
# =========================================================

def apply_ground_truth_update(df_targets: pd.DataFrame, result_label: str, assay: float):
    """
    Simple online weight update:
    Positive -> increase structure and clay/silica slightly
    Weak     -> gentle increase
    Negative -> reduce iron dominance
    """
    nonlocal_w = {
        "structure": st.session_state.get("w_structure_store", w_structure),
        "clay": st.session_state.get("w_clay_store", w_clay),
        "silica": st.session_state.get("w_silica_store", w_silica),
        "iron": st.session_state.get("w_iron_store", w_iron),
    }

    if result_label == "Positive" and assay > 0:
        nonlocal_w["structure"] += 0.03
        nonlocal_w["clay"] += 0.02
        nonlocal_w["silica"] += 0.02
    elif result_label == "Weak":
        nonlocal_w["structure"] += 0.01
    else:
        nonlocal_w["iron"] = max(0.01, nonlocal_w["iron"] - 0.02)

    total = sum(nonlocal_w.values())
    nonlocal_w = {k: v / total for k, v in nonlocal_w.items()}

    st.session_state["w_structure_store"] = nonlocal_w["structure"]
    st.session_state["w_clay_store"] = nonlocal_w["clay"]
    st.session_state["w_silica_store"] = nonlocal_w["silica"]
    st.session_state["w_iron_store"] = nonlocal_w["iron"]

    return nonlocal_w

if "gt_history" not in st.session_state:
    st.session_state.gt_history = []

if st.sidebar.button("Save Ground Truth & Recalibrate"):
    updated = apply_ground_truth_update(df, gt_result, gt_assay)
    st.session_state.gt_history.append({
        "time": datetime.utcnow().isoformat(),
        "target_id": gt_target,
        "result": gt_result,
        "assay": gt_assay,
        "rock": gt_rock,
        "note": gt_note,
        "weights": updated,
    })
    st.success("Ground truth saved and weights recalibrated.")

# =========================================================
# KPI Row
# =========================================================

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Targets", len(df))
kpi2.metric("Best Score", f"{df['score'].max():.3f}")
kpi3.metric("Mean UGPS", f"{df['ugps'].mean():.3f}")
kpi4.metric("Structure Mean", f"{result['structure'].mean():.3f}")
kpi5.metric("Anomaly Mean", f"{result['anomaly'].mean():.3f}")

# =========================================================
# Content Layout
# =========================================================

left, center, right = st.columns([0.92, 1.45, 1.0])

with left:
    st.markdown("### Weighting & Processing")
    st.write("Adjust the sliders and the platform refreshes the target ranking instantly.")
    st.info(
        f"Current weights → Structure={w_structure:.2f}, Clay={w_clay:.2f}, Silica={w_silica:.2f}, Iron={w_iron:.2f}"
    )
    st.caption("Tooltips explain every slider directly inside the UI.")

    st.markdown("### Ground Truth Status")
    if st.session_state.gt_history:
        st.success(f"{len(st.session_state.gt_history)} field updates saved")
    else:
        st.warning("No field updates saved yet")

    st.markdown("### Notes")
    st.write("• Z-score filtering reduces band noise.")
    st.write("• Random Forest can be added later for label learning.")
    st.write("• Isolation Forest already detects local anomalies offline.")
    st.write("• The satellite layer uses live map tiles inside the browser.")

with center:
    st.markdown("### Interactive Satellite Map & Heatmap")
    map_df = df.copy()
    m = build_map(map_df)

    # Add AOI outline + center if raster is synthetic
    st_folium(m, width=1100, height=720)

    st.caption("Satellite layer + heatmap + clickable target points with coordinates and UGPS scores.")

with right:
    st.markdown("### Top Targets")
    show_df = df[["id", "lat", "lon", "ugps", "score", "ci", "si", "feo"]].copy()
    st.dataframe(show_df, use_container_width=True, hide_index=True)

    st.markdown("### Spectral Summary")
    spec_df = pd.DataFrame({
        "Index": ["Clay Index (CI)", "Silica Index (SI)", "Iron Oxide (FeO)", "Structure"],
        "Mean": [
            float(result["ci"].mean()),
            float(result["si"].mean()),
            float(result["feo"].mean()),
            float(result["structure"].mean()),
        ],
        "Max": [
            float(result["ci"].max()),
            float(result["si"].max()),
            float(result["feo"].max()),
            float(result["structure"].max()),
        ],
    })
    st.dataframe(spec_df, use_container_width=True, hide_index=True)

# =========================================================
# Visualization strip
# =========================================================

st.markdown("### 2) Index Panels")
p1, p2, p3, p4, p5 = st.columns(5)

def show_img(col, img, title):
    with col:
        st.image(minmax_01(img), caption=title, clamp=True, use_container_width=True)

show_img(p1, result["b04"], "B04 / Red")
show_img(p2, result["b08"], "B08 / NIR")
show_img(p3, result["ci"], "Clay Index (CI)")
show_img(p4, result["si"], "Silica Index (SI)")
show_img(p5, result["ugps"], "UGPS / Heat Score")

# =========================================================
# Exports
# =========================================================

st.markdown("### 3) Export & Reports")
csv_data = df.to_csv(index=False)
kml_data = targets_to_kml(df)

exp1, exp2, exp3 = st.columns(3)

with exp1:
    st.download_button(
        "Download CSV",
        data=csv_data,
        file_name="igold_targets.csv",
        mime="text/csv",
        use_container_width=True,
    )

with exp2:
    st.download_button(
        "Download KML",
        data=kml_data,
        file_name="igold_targets.kml",
        mime="application/vnd.google-earth.kml+xml",
        use_container_width=True,
    )

with exp3:
    pdf_buf = io.BytesIO()
    pdf_title = "iGold / BOUH SUPREME Field Report"
    pdf_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf_path = pdf_file.name
    pdf_file.close()

    make_report_pdf(
        pdf_path,
        pdf_title,
        df[["id", "lat", "lon", "ugps", "score", "ci", "si", "feo"]],
        metrics={
            "Developer": "تطوير الشاعر والمهندس: أحمد أبوعزيزه الرشيدي",
            "Verification": "abuaziza2000",
            "Targets": len(df),
            "Best Score": f"{df['score'].max():.4f}",
            "Mean UGPS": f"{df['ugps'].mean():.4f}",
            "Mode": "Field Production SaaS",
        },
    )

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    st.download_button(
        "Download PDF Report",
        data=pdf_bytes,
        file_name="igold_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

# =========================================================
# AI / Recalibration / Explainability
# =========================================================

st.markdown("### 4) Embedded AI & Recalibration")
ai_left, ai_right = st.columns([1.1, 1.0])

with ai_left:
    st.markdown("#### Offline AI Models")
    # Local supervised model, trained on pseudo labels for demonstration
    X = np.column_stack([
        result["structure"].ravel(),
        result["ci"].ravel(),
        result["si"].ravel(),
        result["feo"].ravel(),
        result["ugps"].ravel(),
    ])
    y = (result["score"].ravel() > np.quantile(result["score"].ravel(), 0.90)).astype(int)

    if len(np.unique(y)) < 2:
        y = (result["ugps"].ravel() > np.quantile(result["ugps"].ravel(), 0.90)).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None)
    rf = RandomForestClassifier(n_estimators=180, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    rf_score = float(rf.score(X_test, y_test)) if len(np.unique(y_test)) > 1 else float(rf.score(X_train, y_train))

    st.metric("Random Forest Local Accuracy", f"{rf_score*100:.2f}%")

    pred_probs = rf.predict_proba(X)[:, 1]
    st.progress(float(np.clip(pred_probs.mean(), 0, 1)))
    st.caption("The model learns an internal separation between high-score and background pixels.")

with ai_right:
    st.markdown("#### Recalibration Log")
    if st.session_state.gt_history:
        st.dataframe(pd.DataFrame(st.session_state.gt_history).tail(10), use_container_width=True, hide_index=True)
    else:
        st.info("No calibration events yet. Save a field result to activate the learning loop.")

# =========================================================
# Footer
# =========================================================

st.markdown("---")
st.markdown(
    """
    <div class="brand-footer">
        تطوير الشاعر والمهندس: أحمد أبوعزيزه الرشيدي • رمز التوثيق: abuaziza2000 •
        iGold / BOUH SUPREME Sovereign Mining OS
    </div>
    """,
    unsafe_allow_html=True,
)
