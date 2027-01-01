# GeoVision

Maps flood water in Sentinel-1 radar images and measures the flooded area.

[![Tests](https://github.com/skiing22/GeoVision/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/skiing22/GeoVision/actions/workflows/tests.yml)

[![The GeoVision app: radar image, flood map and hand label for a flood in India](docs/demo.png)](https://geovision-mapping.streamlit.app/)

## Links

| | |
|---|---|
| **Live demo** | [geovision-mapping.streamlit.app](https://geovision-mapping.streamlit.app/) (if it is asleep, wake it and give it a minute) |
| **Results** | [Scores](results/metrics.json) · [Example maps](results/examples.png) · [Training curve](results/training.png) |
| **Training notebook** | [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb) |
| **Main code** | [Model and loss](geovision/model.py) · [Training](geovision/train.py) · [Testing](geovision/evaluate.py) · [Prediction](geovision/predict.py) · [Demo app](app.py) |
| **Dataset** | [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) · [Paper](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html) |

## Why radar

Clouds usually cover a flood, so normal satellite photos often show nothing. Radar sees through cloud, and calm water looks dark in it. GeoVision learns to mark that water from hand-labelled examples.

## Results

IoU measures overlap between the predicted and hand-drawn water: 1 is perfect, 0 is no overlap. Scores are from one training run of 60 epochs on a Kaggle T4 GPU. Full numbers are in [`results/metrics.json`](results/metrics.json).

| Method | Size | Test IoU | Test precision | Test recall | Bolivia IoU (unseen flood) |
|---|---|---|---|---|---|
| Otsu, per image | none | 0.228 | 0.249 | 0.734 | 0.399 |
| Fixed VH cut-off (-23.5 dB) | none | 0.534 | 0.742 | 0.656 | 0.543 |
| **U-Net, MobileNetV2** | 6.6M | **0.675** | 0.851 | 0.765 | **0.696** |
| DeepLabV3+, ResNet-34 | 22.4M | 0.663 | 0.821 | 0.774 | 0.693 |

- **The networks help.** U-Net beats the best simple baseline by 0.14 IoU on test and 0.15 on the unseen flood.
- **The bigger model does not.** The two networks are too close to call from one run, and U-Net has about a third of the parameters.
- **It holds up in a new place.** The Bolivia score is as good as the test score, though Bolivia has only 15 images.
- **Flood water is harder than rivers.** U-Net finds 99.5% of permanent water but 64% of flood water in the test images.
- **It is weak in some regions.** U-Net scores 0.88 in Nigeria but only 0.26 in Pakistan. In the Pakistan example below, much of the labelled water does not look dark in the radar image, so there is little for the model to see.

![Flood maps for six events: radar image, hand label, and U-Net result](results/examples.png)

The examples are the first clearly flooded image from six events, chosen without looking at the model's output.

The demo uses U-Net, because it is the smaller of two models with about the same validation score.

## How it works

```mermaid
flowchart LR
    A[Radar image<br>VV and VH] --> B[Scale] --> C[512×512 tiles] --> D[U-Net] --> E[Chance of water<br>per pixel] --> F[Cut-off] --> G[Remove rivers<br>and lakes] --> H[Flood map<br>and area in km²]
    J[Permanent-water map] -.-> G
```

1. **Data.** [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11): 446 radar chips (512×512, VV and VH bands) from 11 flood events, each with a hand-drawn water mask.
2. **Models.** U-Net with a MobileNetV2 encoder (small and fast) and DeepLabV3+ with a ResNet-34 encoder (larger). Both start from ImageNet weights.
3. **Loss.** Binary cross-entropy plus Dice, skipping pixels with no label.
4. **Baselines.** Otsu thresholding per image, and one fixed VH cut-off chosen on the training set. A network is only worth using if it beats these.
5. **Flood or river?** The labels mark all water. Permanent rivers and lakes are removed afterwards with the JRC permanent-water map.
6. **Large images.** Overlapping tiles are predicted and blended. The output GeoTIFF keeps its map position.

### How the scores are kept honest

- The best epoch and the water cut-off are chosen on validation chips, never on test chips.
- Bolivia is a whole flood event left out of training. It shows how the model does in a new place.
- IoU is computed over all pixels together, because averaging over chips is unstable when a chip has almost no water.
- Recall is reported separately for flood water and permanent water.

## Run it

Train on a free Kaggle GPU with [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb), or locally:

```bash
pip install -r requirements-train.txt
python -m geovision.download --out data
python -m geovision.train --model unet
python -m geovision.train --model deeplabv3plus
python -m geovision.evaluate
python -m geovision.export
```

Map a new scene (two bands, VV then VH, in dB):

```bash
pip install -r requirements.txt
python -m geovision.predict scene.tif flood.tif --permanent jrc.tif
```

Start the demo app:

```bash
streamlit run app.py
```

Run the tests, which use a small fake dataset and need no download:

```bash
pytest
```

## Limits

- Wind makes water rough and bright, so it can be missed. Smooth sand, tarmac and radar shadow are dark and can look like water.
- Flooding under trees or between buildings is mostly not visible to this method.
- It uses one image, so it cannot tell a flood from a seasonal lake that is missing from the permanent-water map.
- It maps water, not damage to buildings or roads.

## Data credit

Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). [*Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1.*](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html) CVPR Workshops.

## License

MIT, see [LICENSE](LICENSE).
