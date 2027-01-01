"""Text and diagrams for the explanation tabs of the demo app."""
import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
BOX = 'node [shape=box style="rounded,filled" fillcolor="#eef3f7" color="#9fb4c6" fontname="sans-serif" fontsize=13 margin="0.18,0.12"]; edge [color="#5b7488" fontname="sans-serif" fontsize=11]; bgcolor="transparent";'

WORKFLOW = f"""digraph {{ rankdir=LR; nodesep=0.35; ranksep=0.4; {BOX}
radar [label="Radar image\\nVV and VH bands"];
scale [label="Scale\\nto -1 … 1"];
tiles [label="Cut into\\n512×512 tiles"];
unet [label="U-Net" fillcolor="#1f5f99" fontcolor="white" color="#1f5f99"];
prob [label="Chance of water\\nfor each pixel"];
cut [label="Apply\\ncut-off"];
river [label="Remove rivers\\nand lakes"];
out [label="Flood map\\nand area in km²" fillcolor="#e64033" fontcolor="white" color="#e64033"];
jrc [label="Permanent-water map" fillcolor="white"];
radar -> scale -> tiles -> unet -> prob -> cut -> river -> out; jrc -> river [style=dashed]; }}"""

UNET = f"""digraph {{ rankdir=TB; nodesep=0.9; ranksep=0.32; {BOX}
i [label="Input  512×512, 2 bands" fillcolor="white"];
e1 [label="256×256, 16 channels"]; e2 [label="128×128, 24 channels"]; e3 [label="64×64, 32 channels"]; e4 [label="32×32, 96 channels"];
b [label="Bottleneck  16×16, 1280 channels" fillcolor="#1f5f99" fontcolor="white" color="#1f5f99"];
d4 [label="32×32, 256 channels"]; d3 [label="64×64, 128 channels"]; d2 [label="128×128, 64 channels"]; d1 [label="256×256, 32 channels"];
d0 [label="512×512, 16 channels"]; o [label="Output  512×512, chance of water" fillcolor="#e64033" fontcolor="white" color="#e64033"];
i -> e1 -> e2 -> e3 -> e4 -> b; o -> d0 -> d1 -> d2 -> d3 -> d4 -> b [dir=back];
{{rank=same; i; o}} {{rank=same; e1; d1}} {{rank=same; e2; d2}} {{rank=same; e3; d3}} {{rank=same; e4; d4}}
edge [style=dashed color="#e64033" constraint=false]; e1 -> d1 [label="skip"]; e2 -> d2 [label="skip"]; e3 -> d3 [label="skip"]; e4 -> d4 [label="skip"]; }}"""

TRAINING = f"""digraph {{ rankdir=LR; nodesep=0.3; ranksep=0.4; {BOX}
data [label="Sen1Floods11\\n446 labelled images"];
train [label="Train: 252"]; valid [label="Validation: 89"]; test [label="Test: 90"]; bolivia [label="Bolivia: 15\\nflood never trained on"];
fit [label="Train U-Net\\nand DeepLabV3+"]; pick [label="Pick best epoch\\nand cut-off"];
score [label="Final scores" fillcolor="#1f5f99" fontcolor="white" color="#1f5f99"];
data -> train; data -> valid; data -> test; data -> bolivia; train -> fit -> pick -> score; valid -> pick; test -> score; bolivia -> score; }}"""

NAMES = {"otsu_per_chip": "Otsu cut-off, per image", "global_vh_threshold": "One fixed cut-off",
         "unet": "U-Net (used here)", "deeplabv3plus": "DeepLabV3+"}


def intro():
    st.title("GeoVision")
    st.markdown(
        "#### Finds flood water in satellite radar images and measures how much land is covered.\n"
        "Floods usually come with heavy cloud, so normal satellite photos show little. Radar sends its own signal and "
        "sees through cloud, day or night. Calm water reflects that signal away from the satellite, so it looks **dark**. "
        "GeoVision uses a neural network that learned, from hand-labelled floods, which dark areas are really water.")


def workflow():
    st.subheader("The workflow")
    st.graphviz_chart(WORKFLOW, width="stretch")


def unet():
    st.subheader("Inside the U-Net")
    left, right = st.columns([3, 2], gap="large")
    left.graphviz_chart(UNET, width="stretch")
    right.markdown(
        "**Left side (encoder).** Shrinks the image step by step. It loses detail but learns what a larger area looks "
        "like, such as a river, a field or a flooded plain. This part is MobileNetV2, a small network first trained on "
        "everyday photos (ImageNet).\n\n"
        "**Right side (decoder).** Grows the image back to full size, so every pixel gets an answer.\n\n"
        "**Skip links (dashed red).** Copy fine detail straight across. Without them, flood edges would be blurred.\n\n"
        "**Output.** One number from 0 to 1 per pixel: how likely it is to be water. The network has 6.6 million "
        "weights.")


def method():
    st.subheader("How it was trained and tested")
    st.graphviz_chart(TRAINING, width="stretch")
    left, right = st.columns(2, gap="large")
    left.markdown(
        "**Data.** [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11): radar images from 11 flood events, "
        "each with a water mask drawn by hand.\n\n"
        "**Training.** 60 rounds. Each round takes four random 256×256 crops from every image, with random flips and "
        "quarter turns.\n\n"
        "**Loss.** Cross-entropy checks each pixel. Dice checks the overlap of the whole water area, so the small "
        "water class is not drowned out by land. Pixels with no label are skipped.")
    right.markdown(
        "**Fair testing.** The best epoch and the cut-off were chosen on validation images, never on test images.\n\n"
        "**A new place.** Bolivia was kept out of training completely, to see if the model works on a flood it has "
        "never met.\n\n"
        "**Simple methods first.** Two plain cut-off methods are scored too. A neural network is only worth using if "
        "it beats them.")


def results():
    methods = json.loads((ROOT / "results/metrics.json").read_text())["methods"]
    st.subheader("Results")
    st.markdown("**IoU** is the overlap between predicted and hand-drawn water: 1 is perfect, 0 is none. **Precision** is "
                "how much of the predicted water is right. **Recall** is how much of the real water was found.")
    st.table([{"Method": NAMES[name], "Test IoU": f"{m['test']['iou']:.3f}", "Precision": f"{m['test']['precision']:.3f}",
               "Recall": f"{m['test']['recall']:.3f}", "Bolivia IoU (unseen flood)": f"{m['bolivia']['iou']:.3f}"}
              for name, m in methods.items()])
    st.markdown("U-Net clearly beats the simple methods. DeepLabV3+ has over three times as many weights but does no better, "
                "so the app uses U-Net. Scores are from one training run.")
    st.markdown("**U-Net IoU by flood event.** It is not equally good everywhere.")
    events = {**methods["unet"]["test"]["per_event_iou"], **methods["unet"]["bolivia"]["per_event_iou"]}
    st.bar_chart([{"Event": k, "IoU": v} for k, v in events.items()], x="Event", y="IoU", horizontal=True, sort="-IoU",
                 color="#1f5f99", height=380)
    st.subheader("Where it goes wrong")
    st.markdown(
        "- **Water that is not dark.** Wind makes water rough and bright, and plants can hide it. In the Pakistan sample, "
        "much of the labelled water is not dark in the radar image, and the model misses most of it.\n"
        "- **Dark things that are not water.** Smooth sand, tarmac and radar shadow can look like water.\n"
        "- **Floods are harder than rivers.** In the test images it finds 99.5% of permanent water but 64% of flood water.\n"
        "- **One image only.** It cannot tell a flood from a seasonal lake that is missing from the permanent-water map.")
