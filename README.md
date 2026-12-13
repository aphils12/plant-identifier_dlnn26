# Plant species identification from photographs

Second-epoch project for **Deep Learning Neural Networks** (EDSA 2026/27, NOVA IMS), **Group 4**.

Design choices and their justification are in [`DECISIONS.md`](DECISIONS.md), not here.

## Index

Everything in the project, and where to find it. The folder tree is in [Repository structure](#repository-structure).

| Topic | What | Where |
|---|---|---|
| **Start here** | Goal, team, dataset, species | [Goal](#goal), [Team](#team), [Dataset](#dataset), [The 20 species](#the-20-species) |
| | Set up your computer and Google Colab | [Work environment](#work-environment) |
| **Planning** | Tasks, calendar and votes | [Roadmap](https://claude.ai/artifact/GZKvb4BC4n3HCWbRpXnCjW) |
| | Decision log, assumptions, defense questions | [`DECISIONS.md`](DECISIONS.md) |
| **Data** | Subset, photos per species, how to load it | [`data/README.md`](data/README.md) |
| | List of every image used, with its split | [`data/selection.csv`](data/selection.csv) |
| | Images, checkpoints, models and logs | [Group Drive folder](https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG) |
| | Interactive metadata exploration | [Pl@ntNet-300K Explorer](https://claude.ai/artifact/9nGUrwgrk4SbpkEgSeS6nr) |
| **Notebooks** | Download the subset from Zenodo | [`00_download_data`](notebooks/00_download_data.ipynb) |
| | Image exploration of the subset | [`01_exploration`](notebooks/01_exploration.ipynb) |
| | Metadata exploration of the full dataset | [`01a_metadata_exploration`](notebooks/01a_metadata_exploration.ipynb) |
| | From-scratch CNNs (phase 2) | [`02_baseline_cnn`](notebooks/02_baseline_cnn.ipynb) |
| | Own model with regularization (task 3.1) | [`3.1_own_model_r2`](notebooks/3.1_own_model_r2.ipynb) |
| | Ablation: class CNN vs our CNN, one change at a time | [`3.1b_class_vs_own_ablation_r2`](notebooks/3.1b_class_vs_own_ablation_r2.ipynb) |
| | Transfer learning: feature extraction, VGG16 with the class head (task 3.2) | [`3.2_feature_extraction_vgg16_r2`](notebooks/3.2_feature_extraction_vgg16_r2.ipynb) |
| | Transfer learning: feature extraction, VGG16 with a pooled head (task 3.2) | [`3.2b_vgg16_gap_head_r2`](notebooks/3.2b_vgg16_gap_head_r2.ipynb) |
| | Transfer learning: feature extraction, MobileNetV2 (task 3.2) | [`3.2_feature_extraction_mobilenetv2_r2`](notebooks/3.2_feature_extraction_mobilenetv2_r2.ipynb) |
| | Noise in the validation scores: bootstrap intervals (D3.13) | [`d3.13_bootstrap_val_r2`](notebooks/d3.13_bootstrap_val_r2.ipynb) |
| | Transfer learning: fine-tuning (task 3.3, not run yet) | [`3.3_fine_tuning_r3`](notebooks/3.3_fine_tuning_r3.ipynb) |
| | Efficiency of the candidate models (task 3.5, not run yet) | [`3.5_efficiency_r4`](notebooks/3.5_efficiency_r4.ipynb) |
| | Final model and test set, once (tasks 3.6 and 4.7, not run yet) | [`3.6_final_evaluation_r3`](notebooks/3.6_final_evaluation_r3.ipynb) |
| | Template for new experiments | [`training_template`](notebooks/training_template.ipynb) |
| **Code** | Paths and hyperparameters | [`src/config.py`](src/config.py) |
| | Colab session setup | [`src/colab.py`](src/colab.py) |
| | Species selection and image pipeline | [`src/data.py`](src/data.py) |
| | Architectures | [`src/models.py`](src/models.py) |
| | Training callbacks | [`src/train.py`](src/train.py) (phase 2 only: [`src/callbacks.py`](src/callbacks.py)) |
| | Metrics, efficiency measures and the one-time test evaluation | [`src/evaluate.py`](src/evaluate.py) |
| | Class activation heatmaps (Grad-CAM) | [`src/gradcam.py`](src/gradcam.py) |
| | Chart style | [`src/plots.py`](src/plots.py) |
| | Experiment log | [`src/experiments.py`](src/experiments.py) |
| **Results** | Figures and tables | [`results/figures/`](results/figures), [`results/tables/`](results/tables) |
| **Report** | Task definition (draft) | [`report/01_task_definition.md`](report/01_task_definition.md) |
| **Dependencies** | On your computer, on Colab | [`requirements.txt`](requirements.txt), [`requirements-colab.txt`](requirements-colab.txt) |

## Goal

Identify the **species of a plant from a photograph** taken in real-world conditions.

- **Input:** a photograph of a plant (flower, leaf, fruit, bark or whole plant).
- **Output:** the predicted species, among the 20 chosen species (see [Species](#the-20-species)).
- **Problem type:** image classification with 20 classes.

## Team

Five members, identified in this repository by role. Names are only in the submission.

| Role | Area |
|---|---|
| R1 | Data |
| R2 | Modelling |
| R3 | Evaluation and error analysis |
| R4 | Engineering and reproducibility |
| R5 | Report and coordination |

## Dataset

**Pl@ntNet-300K** (Garcin et al., NeurIPS 2021 Datasets and Benchmarks): 306,087 photographs of 1,000 species, taken by users of the Pl@ntNet app, with an official train, validation and test split.

- Repository: <https://github.com/plantnet/PlantNet-300K>
- Download (v2): <https://zenodo.org/records/10419064>
- Paper: <https://openreview.net/forum?id=eLYinD0TtIt>

The data is **not** stored in the repository. The download instructions are in [`data/README.md`](data/README.md). Each image has its license and author in the metadata, and the dataset must be cited in the report.

The subset used in this project has 34,378 images of 20 species (4.7 GB), with the photo counts below. Counts per species are in [`data/README.md`](data/README.md), and the metadata exploration is in the [Pl@ntNet-300K Explorer](https://claude.ai/artifact/9nGUrwgrk4SbpkEgSeS6nr).

| Split | Images |
|---|---|
| Train | 19,885 |
| Validation | 7,243 |
| Test | 7,250 |

Organs in the photos: flower, leaf, fruit, whole plant (`habit`) and bark.

## The 20 species

Ten pairs of species of the same genus. Each species' `species_id` is in parentheses.

| Genus | Species A | Species B | Family |
|---|---|---|---|
| Cirsium | *Cirsium vulgare* (4) | *Cirsium arvense* (3) | Asteraceae |
| Trifolium | *Trifolium pratense* (112) | *Trifolium repens* (225) | Fabaceae |
| Lamium | *Lamium purpureum* (84) | *Lamium galeobdolon* (171) | Lamiaceae |
| Papaver | *Papaver rhoeas* (200) | *Papaver somniferum* (202) | Papaveraceae |
| Tradescantia | *Tradescantia pallida* (190) | *Tradescantia zebrina* (15) | Commelinaceae |
| Hypericum | *Hypericum perforatum* (11) | *Hypericum calycinum* (406) | Hypericaceae |
| Sedum | *Sedum album* (47) | *Sedum acre* (46) | Crassulaceae |
| Petrosedum | *Petrosedum sediforme* (60) | *Petrosedum rupestre* (186) | Crassulaceae |
| Calendula | *Calendula officinalis* (35) | *Calendula arvensis* (243) | Asteraceae |
| Cucurbita | *Cucurbita pepo* (310) | *Cucurbita maxima* (366) | Cucurbitaceae |

The same species IDs, in label order (0 to 19), are in `SPECIES` in [`src/config.py`](src/config.py).

## Repository structure

```text
plant-identifier_dlnn26/
├── data/              # selection.csv (in git) and downloaded images (not in git; see data/README.md)
├── notebooks/         # exploration and training notebooks (Colab)
├── src/               # shared code
│   ├── config.py      #   paths (local or on Drive) and hyperparameters
│   ├── colab.py       #   setup() for a Colab session
│   ├── data.py        #   selection.csv and tf.data pipeline
│   ├── models.py      #   architectures
│   ├── train.py       #   training and callbacks (make_callbacks)
│   ├── callbacks.py   #   legacy callbacks, phase 2 runs only
│   ├── evaluate.py    #   metrics, confusion matrix, efficiency, test evaluation (once)
│   ├── gradcam.py     #   Grad-CAM heatmaps
│   ├── plots.py       #   chart style
│   └── experiments.py #   log of every run (experiments.csv)
├── models/            # trained weights (not in git)
├── results/
│   ├── figures/       # plots for the report
│   └── tables/        # tables for the report
├── report/            # report (max. 5 pages, Arial 11)
├── DECISIONS.md       # decision log: choices, reasons, assumptions
├── requirements.txt   # local dependencies (TensorFlow/Keras, Python 3.12)
├── requirements-colab.txt # only what Colab is missing
└── README.md
```

## Work environment

Code is written on each member's computer and training runs on **Google Colab**. TensorFlow does not use the GPU natively on Windows, so training on a personal computer is very slow.

### On your computer (editing code and exploring data)

Prerequisites: **Python 3.12** and **Git**.

```bash
# 1. Clone the repository
git clone https://github.com/aphils12/plant-identifier_dlnn26.git
cd plant-identifier_dlnn26

# 2. Create the virtual environment (first time only)
python -m venv .venv

# 3. Activate the environment (every time you open a new terminal)
.venv\Scripts\activate          # Windows (PowerShell)
source .venv/bin/activate       # macOS / Linux

# 4. Install the dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code, select the `.venv` interpreter (`Ctrl+Shift+P` › *Python: Select Interpreter*). In the notebooks, select the same environment as the kernel.

PowerShell may block activating the environment. If so, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### On Google Colab (training)

The code lives on GitHub, the large files live on Drive, and Colab only runs things.

| What | Where |
|---|---|
| Code (`src/`, notebooks) | GitHub |
| Data subset (`plantnet20_v1.zip`, 4.7 GB, and `selection.csv`) | Drive: [`plantnet_dlnn26/`](https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG) |
| Checkpoints, models, logs, figures | Drive: `plantnet_dlnn26/` (`checkpoints/`, `models/`, `logs/`, `results/`) |
| Images during training | The session's local disk (`/content/plantnet20`), copied from the zip at the start |

The data is already in the Drive folder (`plantnet20_v1.zip` and `selection.csv`). The folder is shared with all 5 members as editors, and its storage counts against the quota of whoever created it.

**Once per person**

1. Open the [group folder](https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG), click its name › *Organise* › *Add shortcut* › "My Drive". The code finds the folder by its ID (`DRIVE_FOLDER_ID` in [`src/config.py`](src/config.py)). Whoever created it does not need a shortcut.

**For each experiment**

2. Open [`notebooks/training_template.ipynb`](notebooks/training_template.ipynb) in Colab (`File > Open notebook > GitHub`) and save a copy named `notebooks/<task>_<role>.ipynb` (e.g. `notebooks/3.1_own_model_r2.ipynb`; no personal names in the repository) (`File > Save a copy in GitHub`). Each person works only in their own notebooks.
3. `Runtime > Change runtime type > T4 GPU` and run the cells in order. The first cell mounts Drive, clones or updates the repository and installs [`requirements-colab.txt`](requirements-colab.txt). The second calls `src.colab.setup()`, which checks the GPU, sets the seeds, copies and unzips the data to the local disk (~2–4 min, once per session) and, only if called with `mixed_precision=True`, turns on mixed precision. The phase 3 notebooks call `setup(mixed_precision=False)`.
4. If the session drops, run the notebook again with the **same** `RUN_NAME`: `BackupAndRestore` resumes from the last epoch. For a new experiment, use a new `RUN_NAME`.

Rules:

- **Do not install `tensorflow` or `keras` on Colab** (nor the full `requirements.txt`): use Colab's versions, which already come with GPU support. The versions used are printed at the start of each notebook.
- Changes to `src/` are made on your computer, then committed and pushed. In Colab, run the first cell again (`git pull`) and then `Runtime > Restart session`.
- Final figures and tables for the report are moved from `plantnet_dlnn26/results/` on Drive to `results/` in the repository.
- If the Colab GPU quota runs out: Kaggle Notebooks (~30 h of GPU per week), uploading the same `plantnet20_v1.zip` as a private dataset.
