# GeoVision

Maps flood water in Sentinel-1 radar images and measures the flooded area.

Clouds usually cover a flood, so normal satellite photos often show nothing. Radar sees through cloud, and calm water looks dark in it. GeoVision learns to mark that water from hand-labelled examples.

## Results

Not trained yet. Scores will be added here from `results/metrics.json` after the Kaggle run.

## How it works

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

Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1.* CVPR Workshops.

## License

MIT, see [LICENSE](LICENSE).
