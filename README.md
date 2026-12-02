# Plant species identification from photographs

Second-epoch project for **Deep Learning Neural Networks** (EDSA 2026/27, NOVA IMS), **Group 4**.
5 members, identified in this repository by role (R1 Data, R2 Modelling, R3 Evaluation and error analysis, R4 Engineering and reproducibility, R5 Report and coordination). Names are only in the submission.

## Goal

Identify the **species of a plant from a photograph** taken in real-world conditions.

- **Input:** a photograph of a plant (flower, leaf, fruit, bark or whole plant).
- **Output:** the predicted species, among the 20 chosen species (see [Species](#the-20-species)).
- **Problem type:** image classification with 20 classes.

## Dataset

**Pl@ntNet-300K** (Garcin et al., NeurIPS 2021 Datasets and Benchmarks): 306,087 photographs of 1,000 species, taken by users of the Pl@ntNet app, with an official train, validation and test split.

- Repository: <https://github.com/plantnet/PlantNet-300K>
- Download (v2): <https://zenodo.org/records/10419064>
- Paper: <https://openreview.net/forum?id=eLYinD0TtIt>

The data is **not** stored in the repository. The download instructions are in [`data/README.md`](data/README.md). Each image has its license and author in the metadata, and the dataset must be cited in the report.

## Decisions (22/11/2026)

Made after reviewing the dataset metadata. The full exploration is in the [Pl@ntNet-300K Explorer](https://claude.ai/artifact/9nGUrwgrk4SbpkEgSeS6nr). The alternatives and the justification of each decision are in [`DECISIONS.md`](DECISIONS.md).

| Topic | Decision | Why, according to the data |
|---|---|---|
| Species | **20 species in 10 pairs of the same genus** (see the table below). Rule: the 2 species with the most training photos in each genus with at least 2 species that have ≥ 100 photos in validation and in test (`src/data.py`) | There are hard pairs and easy pairs, which shows whether the network mostly confuses look-alike species. With ≥ 100 photos, the per-species F1 is reliable |
| Cleaning | Exclude the `spp.` classes and repeated names, and also the genera that have a `spp.` class | *Lavandula spp.* and *Pelargonium spp.* overlap with the other species of those genera |
| Training | **Up to 1,000 photos per species** | Balances training (~20,000 photos). Only *Cucurbita maxima* falls below (885) |
| Metric | **Macro-F1**, with accuracy and confusion matrix | The test set is not balanced: it has 111 to 766 photos per species |
| Organs | Train on flower, leaf, fruit, whole plant and bark (exclude `other`, `branch`, `scan` and `none`). In the error analysis, compare only **flower vs. leaf** | The test set has 4,643 flower, 2,350 leaf, 144 fruit, 77 whole plant and 36 bark photos. The organ is also linked to the species (95% of *T. zebrina* photos are leaves) |
| Evaluation | Evaluate on the **full test set** and on a **new-photographers-only test set** | 10.6% of the test photos are from people who also have photos of the same species in the training set used (up to 23.4% for *Cucurbita maxima*) |
| Split | Use the official split unchanged. The test set is used only once | Allows comparison with published results |
| Download | Only the folders of the 20 species (~10 GB), extracted from the remote zip | Zenodo accepts partial downloads (tested on 22/11) |
| Extension | Unknown-species detection, optional and only at the end | Only if the base model is ready by ~11/12 |

### The 20 species

Each species' `species_id` is in parentheses.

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

The same values, ready to use in code:

```python
SPECIES = [4, 3, 112, 225, 84, 171, 200, 202, 190, 15, 11, 406, 47, 46, 60, 186, 35, 243, 310, 366]
TRAIN_CAP = 1000
ORGANS = ["flower", "leaf", "fruit", "habit", "bark"]
```

## Repository structure

```text
plant-identifier_dlnn26/
├── data/              # downloaded data (not in git; see data/README.md)
├── notebooks/         # exploration and training notebooks (Colab)
├── src/               # shared code
│   ├── config.py      #   paths (local or on Drive) and hyperparameters
│   ├── colab.py       #   setup() for a Colab session
│   ├── data.py        #   selection.csv and tf.data pipeline
│   ├── models.py      #   architectures
│   ├── train.py       #   training and callbacks
│   └── evaluate.py    #   metrics and confusion matrix
├── models/            # trained weights (not in git)
├── results/
│   ├── figures/       # plots for the report
│   └── tables/        # tables for the report
├── report/            # report (max. 5 pages, Arial 11)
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
3. `Runtime > Change runtime type > T4 GPU` and run the cells in order. The first cell mounts Drive, clones or updates the repository and installs [`requirements-colab.txt`](requirements-colab.txt). The second calls `src.colab.setup()`, which checks the GPU, sets the seeds, copies and unzips the data to the local disk (~2–4 min, once per session) and turns on mixed precision.
4. If the session drops, run the notebook again with the **same** `RUN_NAME`: `BackupAndRestore` resumes from the last epoch. For a new experiment, use a new `RUN_NAME`.

Rules:

- **Do not install `tensorflow` or `keras` on Colab** (nor the full `requirements.txt`): use Colab's versions, which already come with GPU support. The versions used are printed at the start of each notebook.
- Changes to `src/` are made on your computer, then committed and pushed. In Colab, run the first cell again (`git pull`) and then `Runtime > Restart session`.
- Final figures and tables for the report are moved from `plantnet_dlnn26/results/` on Drive to `results/` in the repository.
- If the Colab GPU quota runs out: Kaggle Notebooks (~30 h of GPU per week), uploading the same `plantnet20_v1.zip` as a private dataset.

## Submission

- **Deadline:** 18 December 2026, on Moodle (Turnitin).
- **File:** a single `GROUP 4.zip` with the code, the dataset link and the report.
- Also fill in the professor's Excel file with the group's details.
