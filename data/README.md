# Image data

We use [Pl@ntNet-300K, version 2](https://zenodo.org/records/10419064). The dataset licence is CC BY 4.0. The metadata also lists the author and licence for each photograph.

## Selecting the photographs

On 23 November 2026 we used [the download notebook](../notebooks/0_download_data.ipynb) to retrieve the folders for our 20 species from the 41.8 GB archive. The group keeps the resulting archive in the shared Google Drive folder `plantnet_dlnn26`.

We kept photographs of flowers, leaves, fruit, whole plants (`habit`) and bark. We sampled up to 1,000 training photographs per species using seed 42. We kept all eligible photographs in the original validation and test sets.

| split | images |
|---|---|
| train | 19,885 |
| val | 7,243 |
| test | 7,250 |
| total | 34,378 |

Images per species and split (pairs of the same genus, in label order 0 to 19):

| label | species | train | val | test |
|---|---|---|---|---|
| 0 | Cirsium vulgare | 1000 | 648 | 647 |
| 1 | Cirsium arvense | 1000 | 427 | 426 |
| 2 | Trifolium pratense | 1000 | 632 | 633 |
| 3 | Trifolium repens | 1000 | 419 | 420 |
| 4 | Lamium purpureum | 1000 | 562 | 562 |
| 5 | Lamium galeobdolon | 1000 | 343 | 342 |
| 6 | Papaver rhoeas | 1000 | 499 | 501 |
| 7 | Papaver somniferum | 1000 | 305 | 303 |
| 8 | Tradescantia pallida | 1000 | 253 | 253 |
| 9 | Tradescantia zebrina | 1000 | 247 | 248 |
| 10 | Hypericum perforatum | 1000 | 762 | 766 |
| 11 | Hypericum calycinum | 1000 | 243 | 243 |
| 12 | Sedum album | 1000 | 309 | 309 |
| 13 | Sedum acre | 1000 | 211 | 213 |
| 14 | Petrosedum sediforme | 1000 | 196 | 196 |
| 15 | Petrosedum rupestre | 1000 | 163 | 163 |
| 16 | Calendula officinalis | 1000 | 602 | 604 |
| 17 | Calendula arvensis | 1000 | 130 | 130 |
| 18 | Cucurbita pepo | 1000 | 180 | 180 |
| 19 | Cucurbita maxima | 885 | 112 | 111 |

No image and no observation (`PN_observation_id`) is in more than one split.

Files in the Drive folder:

```text
plantnet_dlnn26/
├── plantnet20_v1.zip            # images/<split>/<species_id>/<PN_hash>.jpg (4.7 GB)
├── selection.csv                # one row per image: species, organ, author, license, split, path
├── plantnet300K_metadata.csv    # original metadata (all 306,087 images)
├── species_metadata.csv         # original species list (1000 species)
└── 00_download_data.ipynb
```

## Loading the images in Colab

1. Add a shortcut to the shared folder in your Drive (right click > Organise > Add shortcut > My Drive).
2. Run the first two cells of any Phase 3 notebook (e.g. [`3.1a_own_model_r2`](../notebooks/3.1a_own_model_r2.ipynb)). They mount Drive, clone the repository and call `src.colab.setup()` to extract the archive to the Colab session.

```python
from src.data import make_datasets
ds = make_datasets(img_size=150, splits=("train", "val"))   # uint8 images, labels 0-19
train_ds, val_ds = ds["train"], ds["val"]
val_frame = ds.frames["val"]   # one row per validation image, same order as predict()
```

Colab reads the images from `/content/plantnet20` because opening thousands of small files directly from Drive is slow. If you have the shared archive, you can skip the download notebook. We reserve the test set for the final model. Loading it requires `allow_test=True`.

## Checking the split

[selection.csv](selection.csv) lists every photograph and its split. All models use this list. To reproduce it, place `plantnet300K_metadata.csv` and `species_metadata.csv` in `data/raw/` and run `python -m src.data` from the repository root. The expected output includes `same as data/selection.csv: True`.

A photographer can contribute to several splits. For the additional test analysis, we exclude the 766 test photographs for which the same photographer contributed a training photograph of the same species. The remaining 6,484 photographs may include contributors who photographed other species in the training set.

The [experiment log](../src/experiments.py) records results in `experiments.csv` on Drive.
