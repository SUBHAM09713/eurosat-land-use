# EuroSAT land-use classification: RGB vs 13 bands, and an honest test split

![tests](https://github.com/SUBHAM09713/eurosat-land-use/actions/workflows/tests.yml/badge.svg)

Classifies 64×64 Sentinel-2 satellite patches into 10 land-use classes (forest, river, highway, crops, residential…) with the full 13-band multispectral data, and checks two things that most EuroSAT notebooks skip:

1. **Does the usual random train/test split overstate accuracy?** EuroSAT patches come in clusters cut from the same scenes, so a random split puts near-neighbours of every test patch into training. I read each patch's coordinates from its GeoTIFF, grouped patches into 0.5° grid cells (roughly 35–55 km), and held out **whole regions** for testing.
2. **Do the extra 10 spectral bands actually help, and which ones does the model use?**

## Results

27,000 patches, 950 grid cells, 12 epochs per model, one seed each. RTX 3050 laptop GPU, 15 minutes for everything.

![random vs spatial](assets/random_vs_spatial.png)

| Model | Random split | Spatial split (unseen regions) | Drop |
|---|---|---|---|
| Random forest on band statistics + NDVI/NDWI/NDBI | 91.0% | 88.2% | −2.8 |
| ResNet-18, RGB only, ImageNet-pretrained | 98.3% | 97.6% | −0.8 |
| ResNet-18, 13 bands, ImageNet-pretrained | **98.7%** | **97.7%** | −1.0 |
| ResNet-18, 13 bands, from scratch | 97.7% | 94.6% | −3.1 |

What I take from this:

- **The random split does flatter every model**, but by much less than I expected for the pretrained networks (about 1 point). The models that learn more from the data itself lose more when the test regions are new: the from-scratch ResNet loses 3.1 points and the random forest 2.8.
- **On unseen regions, 13 bands barely beat RGB** when both start from ImageNet weights: 97.7% vs 97.6%. With one seed per model, that gap is noise. The extra bands mattered more on the random split (+0.4).
- **Pretraining matters more than the extra bands**: the same 13-band network from scratch is 3.1 points worse on new regions, even though ImageNet has never seen a short-wave infrared band. (The 13-band model copies the pretrained red, green and blue filters onto bands B04/B03/B02 and starts the other 10 bands from the average of those filters, all rescaled so the first layer's output stays the same size.)
- The hand-made-features random forest is a respectable 88% on new regions, about 10 points behind the CNNs.

### Which bands does the model use?

Permutation importance on the spatial test set: shuffle one group of bands between patches and see how much accuracy is lost.

![band importance](assets/band_importance.png)

- Visible RGB matters most (18 points).
- **The three atmospheric bands cost 8.8 points**, more than short-wave infrared (8.1), red edge (5.9) or near infrared (1.4). B01 (aerosols), B09 (water vapour) and B10 (cirrus) are meant for atmospheric correction and say little about the ground at 60 m resolution. My guess is that the model partly uses them to recognise *conditions* (scene, season, haze) that happen to correlate with class in this dataset. That would be a shortcut, and I haven't proved it. The obvious next experiment is to retrain without them and compare on the spatial split.
- Near infrared looks unimportant, but that's partly an artefact of the method: B8A (in the red-edge group) carries almost the same information, so scrambling B08 alone loses little. Permutation importance undervalues bands that have a close copy.

### Where the best model still fails

Per-class F1 on unseen regions (13-band pretrained): River 0.995, SeaLake 0.998 and Highway 0.986 are near perfect. **Herbaceous vegetation is the weak class (0.919)**, confused with forest (14 patches), residential (13), pasture and permanent crop. Permanent crop (0.945) is mostly confused with herbaceous vegetation and annual crop.

![confusion](assets/confusion_spatial.png)

### The split

![split map](assets/split_map.png)

Red cells were held out for testing (about 20% of patches); validation cells (10%) were picked the same way and used only for choosing the best epoch.

## How it works

- `src/data.py`: unzips EuroSAT_MS once into a uint16 memory-mapped array (27,000 × 13 × 64 × 64, about 2.8 GB), reads each patch's centre coordinates with rasterio, and builds the random and spatial splits. It also computes the band statistics and spectral indices (NDVI, NDWI, NDBI) for the random forest.
- `src/model.py`: ResNet-18 with the first convolution widened to 13 input channels, keeping the pretrained RGB weights on the matching bands; also the patch dataset with flip and 90° rotation augmentation.
- `src/run.py`: trains the four models on both splits (keeping the epoch with the best validation accuracy), then runs band permutation importance and the per-class analysis. Satellite images have no "up", so any flip or 90° rotation is a valid training view.
- `src/plots.py`: the figures above.

## Run it

```bash
pip install -r requirements.txt
mkdir -p data && wget -O data/EuroSAT_MS.zip https://zenodo.org/records/7711810/files/EuroSAT_MS.zip   # 2 GB
SMOKE=1 python -m src.run    # quick check on a subset
python -m src.run            # full run, ~15 min on a 4 GB laptop GPU
pytest -q
```

Results land in `results/metrics.json` and the plots in `assets/`.

## Limitations

- One seed per model. Differences under about 0.5 points (like RGB vs 13 bands on the spatial split) shouldn't be read as real.
- A 0.5° cell is a simple stand-in for "a different region". Neighbouring cells can still share landscape types, so the spatial result is closer to "new nearby regions" than "a new country".
- 12 epochs and no hyperparameter search. Longer training would probably close some of the from-scratch gap.
- The atmospheric-band finding is a hypothesis, not a demonstrated shortcut.

## Data

EuroSAT (Helber et al., 2019, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification"), the multispectral version from Zenodo. The dataset isn't included in this repo; the command above downloads it.
