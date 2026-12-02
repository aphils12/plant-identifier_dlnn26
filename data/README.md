# Data

The images are not in the repository. They are in the shared Google Drive folder `plantnet_dlnn26`.

## Pl@ntNet-300K

- Download (v2): <https://zenodo.org/records/10419064>
- License: CC BY 4.0 (each image also has its own author and license in the metadata)

## Our subset

Downloaded on 23/11/2026 with `notebooks/00_download_data.ipynb`. It only downloads the folders of our 20 species from the Zenodo zip (41.8 GB in total), and keeps:

- organs: flower, leaf, fruit, habit, bark
- train: max 1000 images per species (seed 42)
- val and test: all images of these species and organs (official split)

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

## How to use it

1. Add a shortcut to the shared folder in your Drive (right click > Organise > Add shortcut > My Drive).
2. Start from `notebooks/training_template.ipynb`. Its first two cells mount Drive, clone the repo and call `src.colab.setup()`, which finds the group folder (also through a shortcut, by its ID), copies the zip to the Colab disk and unzips it. Then:

```python
from src.data import make_datasets
ds = make_datasets(img_size=150, splits=("train", "val"))   # uint8 images, labels 0-19
train_ds, val_ds = ds["train"], ds["val"]
val_frame = ds.frames["val"]   # one row per validation image, same order as predict()
```

The images are read from `/content/plantnet20` (Colab disk), not directly from Drive, because Drive is very slow with many small files. `make_datasets` refuses the test split unless `allow_test=True`: the test set is used once, for the final model.

There is no need to run `00_download_data.ipynb` again.

## Split

`data/selection.csv` (in the repo) is a copy of the list in Drive: one row per image with its split. All models use this same split.

`src/data.py` rebuilds it from the original metadata: it chooses the 20 species, builds the list and checks that no observation is in two splits. To check it, put `plantnet300K_metadata.csv` and `species_metadata.csv` in `data/raw/` and run `python -m src.data` from the repo root. It prints `same as data/selection.csv: True`. Experiment results go to `experiments.csv` in the Drive folder (see `src/experiments.py`).
