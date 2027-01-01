"""GeoVision demo. Run with: streamlit run app.py"""
import io
from pathlib import Path

import numpy as np
import rasterio
import streamlit as st

import explain
from geovision.predict import (FLOOD, NO_DATA, PERMANENT, Predictor, area_km2, classify, predict_probability,
                               read_permanent, read_scene)
from geovision.radar import normalise

DEMO = Path(__file__).parent / "demo"
SAMPLES = DEMO / "samples"
MAX_PIXELS = 2048 * 2048  # keeps memory low on free hosting
RED, BLUE = (0.90, 0.25, 0.20), (0.15, 0.45, 0.80)

st.set_page_config(page_title="GeoVision flood mapping", layout="wide")
explain.intro()

if not (DEMO / "model.onnx").exists():
    st.error("No trained model found in demo/. Run the Kaggle notebook first (see the README).")
    st.stop()


@st.cache_resource
def load_predictor():
    return Predictor(DEMO)


predictor = load_predictor()


@st.cache_data(show_spinner="Mapping water...", max_entries=8)
def run(data):
    with rasterio.open(io.BytesIO(data)) as f:
        if f.width * f.height > MAX_PIXELS:
            raise ValueError("The image is too large for this demo. Use the command line for full scenes.")
    db, valid, transform, crs = read_scene(io.BytesIO(data))
    return db, valid, transform, crs, predict_probability(db, predictor.tile)


def choose_image():
    """Sidebar controls. Returns the scene, permanent-water mask, hand label (samples only) and cut-off."""
    names = sorted(p.name.replace("_S1Hand.tif", "") for p in SAMPLES.glob("*_S1Hand.tif"))
    label = None
    if st.sidebar.radio("Image", ["Sample flood", "Upload GeoTIFF"]) == "Sample flood":
        india = next((i for i, n in enumerate(names) if n.startswith("India")), 0)
        chip = st.sidebar.selectbox("Flood event", names, index=india, format_func=lambda n: n.replace("_", " "))
        scene, permanent, label = (SAMPLES / f"{chip}_{layer}.tif" for layer in ("S1Hand", "JRCWaterHand", "LabelHand"))
    else:
        scene = st.sidebar.file_uploader("Two bands, VV then VH, in dB", type=["tif", "tiff"])
        permanent = st.sidebar.file_uploader("Permanent water mask (optional, 1 = water)", type=["tif", "tiff"])
    threshold = st.sidebar.slider("Water cut-off", 0.05, 0.95, float(predictor.threshold), 0.05,
                                  help="Lower finds more water but gives more false alarms.")
    return scene, permanent, label, threshold


def analyse(scene, permanent_file, threshold):
    """Run every step and keep the result of each one, so the app can show them."""
    data = scene.read_bytes() if isinstance(scene, Path) else scene.getvalue()
    db, valid, transform, crs, probability = run(data)
    permanent = read_permanent(permanent_file, valid.shape, transform, crs) if permanent_file else None
    classes = classify(probability, threshold, valid, permanent)
    vv, vh = (normalise(db) + 1) / 2
    overlay = np.repeat(vh[..., None], 3, axis=2)
    overlay[classes == FLOOD], overlay[classes == PERMANENT] = RED, BLUE
    area = {c: f"{area_km2(classes, c, transform, crs):.2f} km²" if crs else "unknown" for c in (FLOOD, PERMANENT)}
    return {"vv": vv, "vh": vh, "probability": np.where(valid, probability, 0), "classes": classes, "overlay": overlay,
            "area": area, "has_permanent": permanent is not None, "transform": transform, "crs": crs}


def to_geotiff(r):
    buffer = io.BytesIO()
    height, width = r["classes"].shape
    with rasterio.open(buffer, "w", driver="GTiff", height=height, width=width, count=1, dtype="uint8", nodata=NO_DATA,
                       transform=r["transform"], crs=r["crs"]) as f:
        f.write(r["classes"], 1)
    return buffer.getvalue()


def show_map(r, label_path):
    first, second = st.columns(2)
    first.metric("Flood water" if r["has_permanent"] else "All water", r["area"][FLOOD])
    if r["has_permanent"]:
        second.metric("Permanent water", r["area"][PERMANENT])
    columns = st.columns(3 if label_path else 2)
    columns[0].image(r["vh"], caption="Radar image (VH)", width="stretch")
    columns[1].image(r["overlay"], caption="Red: flood water. Blue: permanent water.", width="stretch")
    if label_path:
        with rasterio.open(label_path) as f:
            label = f.read(1)
        truth = np.where(label < 0, 0.5, label == 1).astype(float)
        columns[2].image(truth, caption="Hand label. White: water. Grey: not labelled.", width="stretch")
    st.download_button("Download map as GeoTIFF", to_geotiff(r), "flood_map.tif", "image/tiff")


def show_steps(r, threshold):
    st.subheader("Step by step on the image you chose")
    water = np.isin(r["classes"], (FLOOD, PERMANENT)).astype(float)
    steps = [
        (r["vv"], "1. Radar, VV band", "The satellite sends and receives the signal upright. Good at showing open water, but wind affects it more."),
        (r["vh"], "2. Radar, VH band", "The signal comes back turned on its side. Water is very dark here. Both bands go into the model, scaled the same way for every image."),
        (r["probability"], "3. U-Net output", "The chance that each pixel is water. Black is 0, white is 1, and grey means the model is unsure."),
        (water, "4. After the cut-off", f"Every pixel above {threshold:.2f} becomes water. Move the slider in the sidebar to see this change."),
        (r["overlay"], "5. Rivers removed" if r["has_permanent"] else "5. Water map", "Water on the permanent-water map turns blue. What is left, in red, is the flood."
         if r["has_permanent"] else "No permanent-water map was given, so rivers and lakes are still counted."),
        (None, "6. Area", "Count the red pixels and multiply by the ground size of one pixel."),
    ]
    for start in (0, 3):
        for column, (image, title, text) in zip(st.columns(3, gap="large"), steps[start:start + 3]):
            column.markdown(f"**{title}**")
            if image is not None:
                column.image(image, width="stretch")
            else:
                column.metric("Flood water" if r["has_permanent"] else "All water", r["area"][FLOOD])
            column.write(text)


scene, permanent_file, label_path, threshold = choose_image()
result = None
map_tab, how_tab, method_tab = st.tabs(["Flood map", "How it works", "Method and results"])
with map_tab:
    if scene is None:
        st.info("Upload a Sentinel-1 GeoTIFF in the sidebar to start.")
    else:
        try:
            result = analyse(scene, permanent_file, threshold)
            show_map(result, label_path)
        except (ValueError, rasterio.errors.RasterioError) as error:
            st.error(str(error))
with how_tab:
    explain.workflow()
    if result:
        show_steps(result, threshold)
    explain.unet()
with method_tab:
    explain.method()
    explain.results()
st.caption("A research demo, not for emergency decisions. [Code on GitHub](https://github.com/skiing22/GeoVision)")
