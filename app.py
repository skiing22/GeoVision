"""GeoVision demo. Run with: streamlit run app.py"""
import io
from pathlib import Path

import numpy as np
import rasterio
import streamlit as st

from geovision.predict import (FLOOD, NO_DATA, PERMANENT, Predictor, area_km2, classify, predict_probability,
                               read_permanent, read_scene)

DEMO = Path(__file__).parent / "demo"
SAMPLES = DEMO / "samples"
MAX_PIXELS = 2048 * 2048  # keeps memory low on free hosting

st.set_page_config(page_title="GeoVision flood mapping", layout="wide")
st.title("GeoVision")
st.write("Maps flood water in Sentinel-1 radar images. Radar sees through cloud, and calm water looks dark in it.")

if not (DEMO / "model.onnx").exists():
    st.error("No trained model found in demo/. Run the Kaggle notebook first (see the README).")
    st.stop()


@st.cache_resource
def load_predictor():
    return Predictor(DEMO)


predictor = load_predictor()
names = sorted(p.name.replace("_S1Hand.tif", "") for p in SAMPLES.glob("*_S1Hand.tif"))
source = st.sidebar.radio("Image", ["Sample flood", "Upload GeoTIFF"])
label_path = None
if source == "Sample flood":
    chip = st.sidebar.selectbox("Flood event", names, index=next((i for i, n in enumerate(names) if n.startswith("India")), 0),
                                format_func=lambda n: n.replace("_", " "))
    scene, permanent_file = SAMPLES / f"{chip}_S1Hand.tif", SAMPLES / f"{chip}_JRCWaterHand.tif"
    label_path = SAMPLES / f"{chip}_LabelHand.tif"
else:
    scene = st.sidebar.file_uploader("Two bands, VV then VH, in dB", type=["tif", "tiff"])
    permanent_file = st.sidebar.file_uploader("Permanent water mask (optional, 1 = water)", type=["tif", "tiff"])
    if scene is None:
        st.info("Upload a Sentinel-1 GeoTIFF in the sidebar to start.")
        st.stop()
threshold = st.sidebar.slider("Water cut-off", 0.05, 0.95, float(predictor.threshold), 0.05,
                              help="Lower finds more water but gives more false alarms.")


@st.cache_data(show_spinner="Mapping water...", max_entries=8)
def run(data):
    with rasterio.open(io.BytesIO(data)) as f:
        if f.width * f.height > MAX_PIXELS:
            raise ValueError("The image is too large for this demo. Use the command line for full scenes.")
    db, valid, transform, crs = read_scene(io.BytesIO(data))
    return db, valid, transform, crs, predict_probability(db, predictor.tile)


try:
    data = scene.read_bytes() if isinstance(scene, Path) else scene.getvalue()
    db, valid, transform, crs, probability = run(data)
    permanent = read_permanent(permanent_file, valid.shape, transform, crs) if permanent_file else None
except (ValueError, rasterio.errors.RasterioError) as error:
    st.error(str(error))
    st.stop()

classes = classify(probability, threshold, valid, permanent)
radar = np.clip((np.nan_to_num(db[1], nan=-32) + 32) / 27, 0, 1)
overlay = np.repeat(radar[..., None], 3, axis=2)
overlay[classes == FLOOD] = (0.90, 0.25, 0.20)
overlay[classes == PERMANENT] = (0.15, 0.45, 0.80)

if crs is not None:
    first, second = st.columns(2)
    first.metric("Flood water" if permanent is not None else "All water", f"{area_km2(classes, FLOOD, transform, crs):.2f} km²")
    if permanent is not None:
        second.metric("Permanent water", f"{area_km2(classes, PERMANENT, transform, crs):.2f} km²")

columns = st.columns(3 if label_path else 2)
columns[0].image(radar, caption="Radar image (VH)", width="stretch")
columns[1].image(overlay, caption="Red: flood water. Blue: permanent water.", width="stretch")
if label_path:
    with rasterio.open(label_path) as f:
        label = f.read(1)
    truth = np.repeat(np.where(label < 0, 0.5, label == 1)[..., None], 3, axis=2).astype(float)
    columns[2].image(truth, caption="Hand label. White: water. Grey: not labelled.", width="stretch")

buffer = io.BytesIO()
with rasterio.open(buffer, "w", driver="GTiff", height=classes.shape[0], width=classes.shape[1], count=1, dtype="uint8",
                   nodata=NO_DATA, transform=transform, crs=crs) as f:
    f.write(classes, 1)
st.download_button("Download map as GeoTIFF", buffer.getvalue(), "flood_map.tif", "image/tiff")
st.caption(f"Model: {predictor.name}. A research demo, not for emergency decisions.")
