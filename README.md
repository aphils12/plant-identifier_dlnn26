# Identifying plant species from photographs

Deep Learning Neural Networks, NOVA IMS, EDSA 2026/27. Group 4, second assessment period.

We use a single photograph to identify a plant from a set of 20 species. The species form ten pairs, each from a different genus. This lets us measure how often the model confuses closely related species. We compare a convolutional neural network (CNN) trained from scratch with VGG16 and MobileNetV2, both pre-trained on ImageNet.

## Reading the results

We select the training epoch with the lowest validation loss for each model. We then compare the saved models using validation macro-F1, which gives each species equal weight. The epoch with the highest accuracy can differ from the one we save.

For example, after fine-tuning VGG16, validation macro-F1 rose from 0.585 to 0.738. The model confused the two species in a pair less often, yet these mistakes rose from 33.4% to 43.9% of all errors because other errors fell faster. These are validation results from [experiment 3.3](DECISIONS.md), recorded on 13 December.

## Where to start

The [task definition](report/01_task_definition.md) explains the scope of the study. For the image selection and class labels, see the [data guide](data/README.md). The [decision log](DECISIONS.md) records the reasons for our choices and any changes to the experiments.

| Topic | What | Where |
|---|---|---|
| **Project** | Team and species | [Team](#team), [Dataset](#dataset), [The 20 species](#the-20-species) |
| | Set up your computer and Google Colab | [Work environment](#work-environment) |
| **Planning** | Tasks, calendar and votes | [Roadmap](https://claude.ai/artifact/GZKvb4BC4n3HCWbRpXnCjW) |
| | Decision log, assumptions, defence questions | [`DECISIONS.md`](DECISIONS.md) |
| **Data** | Subset, photos per species, how to load it | [`data/README.md`](data/README.md) |
| | List of every image used, with its split | [`data/selection.csv`](data/selection.csv) |
| | Images, checkpoints, models and logs | [Group Drive folder](https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG) |
| | Interactive metadata exploration | [Pl@ntNet-300K Explorer](https://claude.ai/artifact/9nGUrwgrk4SbpkEgSeS6nr) |
| **Notebooks** | Download the subset from Zenodo | [`00_download_data`](notebooks/00_download_data.ipynb) |
| | Image exploration of the subset | [`01_exploration`](notebooks/01_exploration.ipynb) |
| | Metadata exploration of the full dataset | [`01a_metadata_exploration`](notebooks/01a_metadata_exploration.ipynb) |
| | CNNs trained from scratch (phase 2) | [`02_baseline_cnn`](notebooks/02_baseline_cnn.ipynb) |
| | Our CNN with regularisation (task 3.1) | [`3.1_own_model_r2`](notebooks/3.1_own_model_r2.ipynb) |
| | Changing one feature of the classroom CNN at a time | [`3.1b_class_vs_own_ablation_r2`](notebooks/3.1b_class_vs_own_ablation_r2.ipynb) |
| | The same ablation, depth (`depth5`) and input size (`px180`) | [`3.1b_ablation_depth5_px180_r1`](notebooks/3.1b_ablation_depth5_px180_r1.ipynb) |
| | Frozen VGG16 with a dense classifier (task 3.2) | [`3.2_feature_extraction_vgg16_r2`](notebooks/3.2_feature_extraction_vgg16_r2.ipynb) |
| | Frozen VGG16 with global average pooling (task 3.2) | [`3.2b_vgg16_gap_head_r2`](notebooks/3.2b_vgg16_gap_head_r2.ipynb) |
| | Frozen MobileNetV2 (task 3.2) | [`3.2_feature_extraction_mobilenetv2_r2`](notebooks/3.2_feature_extraction_mobilenetv2_r2.ipynb) |
| | Uncertainty in validation scores using bootstrap intervals (D3.13) | [`d3.13_bootstrap_val_r2`](notebooks/d3.13_bootstrap_val_r2.ipynb) |
| | Fine-tuning the last block of VGG16 (task 3.3) | [`3.3_fine_tuning_r3`](notebooks/3.3_fine_tuning_r3.ipynb) |
| | Fine-tuning the last block of MobileNetV2 (task 3.3) | [`3.3_fine_tuning_mobilenetv2_r2`](notebooks/3.3_fine_tuning_mobilenetv2_r2.ipynb) |
| | Efficiency of the candidate models (task 3.5, pending) | [`3.5_efficiency_r4`](notebooks/3.5_efficiency_r4.ipynb) |
| | Final model selection and test results (tasks 3.6 and 4.7, pending) | [`3.6_final_evaluation_r3`](notebooks/3.6_final_evaluation_r3.ipynb) |
| | Template for new experiments | [`training_template`](notebooks/training_template.ipynb) |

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

The repository contains the image list. The [data guide](data/README.md) explains how to obtain the photographs. The metadata records the author and licence for each image.

Our subset contains 34,378 photographs of 20 species (4.7 GB). We use the validation set to compare models and reserve the test set for the final evaluation.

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

## Code and results

The modules in [src](src/) cover [configuration](src/config.py), [Colab setup](src/colab.py), [data loading](src/data.py), [models](src/models.py) and [training](src/train.py). Phase 2 used [a separate set of callbacks](src/callbacks.py).

We [record each run](src/experiments.py) in `experiments.csv` on Drive. The [evaluation code](src/evaluate.py) calculates the metrics and measures inference time. The [Grad-CAM module](src/gradcam.py) and [plotting functions](src/plots.py) support the error analysis. Selected [figures](results/figures/) and [tables](results/tables/) are stored in the repository.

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

Colab loads the code from GitHub and the images from Google Drive.

| What | Where |
|---|---|
| Code (`src/`, notebooks) | GitHub |
| Data subset (`plantnet20_v1.zip`, 4.7 GB, and `selection.csv`) | Drive: [`plantnet_dlnn26/`](https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG) |
| Checkpoints, models, logs, figures | Drive: `plantnet_dlnn26/` (`checkpoints/`, `models/`, `logs/`, `results/`) |
| Images during training | The session's local disk (`/content/plantnet20`), copied from the zip at the start |

The group shares the image archive and the selection file on Drive.

### Setting up Drive

If another group member owns the [shared folder](https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG), add a shortcut in My Drive. Colab uses the folder ID in [config.py](src/config.py) to locate it.

### Running an experiment

1. Open the [training template](notebooks/training_template.ipynb) in Colab and save a copy as `notebooks/<task>_<role>.ipynb`. Use a separate notebook for each model.
2. Select a T4 GPU and run the cells in order. The first cell mounts Drive, updates the repository and installs the [Colab dependencies](requirements-colab.txt). Use the TensorFlow and Keras versions supplied by Colab.
3. Check the GPU and precision settings printed during setup. The main 224 px comparisons use mixed precision. The experiment in 3.1b uses float32. Colab extracts the photographs to local storage once per session.
4. Give each new experiment a unique `RUN_NAME`. Reuse a name only to resume an interrupted run from its backup. The log records one row per epoch.

After changing a module in `src/`, push the update to GitHub, run the first cell again and restart the Colab session. Copy the figures and tables selected for the report from Drive to [results](results/).

If Colab has no GPU available, the group can also use Kaggle Notebooks with a private copy of `plantnet20_v1.zip`. The Drive setup and data paths will need to be adapted.
