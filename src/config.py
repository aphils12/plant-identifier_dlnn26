"""Paths and hyperparameters shared by the project.

The same names work on a personal computer and on Colab: only what they point to
changes. On Colab, everything that must survive the end of the session
(checkpoints, logs, results) goes to the group's Google Drive folder, DRIVE_DIR.
The data (plantnet20_v1.zip and selection.csv) is also there, generated on
23/11/2026 by the notebook 00_download_data.ipynb.
"""
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _in_colab():
    # find_spec("google.colab") raises ModuleNotFoundError, instead of returning None,
    # when no "google" package is installed at all (a local Python without TensorFlow).
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


IN_COLAB = _in_colab()

# --- Data (see DECISIONS.md, D1.5) ----------------------------
SPECIES = [4, 3, 112, 225, 84, 171, 200, 202, 190, 15, 11, 406, 47, 46, 60, 186, 35, 243, 310, 366]
TRAIN_CAP = 1000                       # max training photos per species
ORGANS = ["flower", "leaf", "fruit", "habit", "bark"]
SPLITS = ["train", "val", "test"]

# --- Paths ------------------------------------------------------------------
# The group's shared Drive folder:
# https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG
# Each member adds a shortcut to it in "My Drive". Colab mounts shortcuts
# under .shortcut-targets-by-id/<ID>/<name>, so it is found by ID whatever
# its name. For the folder's owner (no shortcut), the name is used.
DRIVE_FOLDER_ID = "1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG"
DRIVE_FOLDER_NAME = os.environ.get("PLANTNET_DRIVE_NAME", "plantnet_dlnn26")
DRIVE_ROOT = Path("/content/drive")


def _find_drive_dir():
    if "PLANTNET_DRIVE_DIR" in os.environ:
        return Path(os.environ["PLANTNET_DRIVE_DIR"])
    by_id = DRIVE_ROOT / ".shortcut-targets-by-id" / DRIVE_FOLDER_ID
    if by_id.is_dir():
        subdirs = [p for p in by_id.iterdir() if p.is_dir()]
        if len(subdirs) == 1:
            return subdirs[0]
    return DRIVE_ROOT / "MyDrive" / DRIVE_FOLDER_NAME


# Only reliable after drive.mount(): the notebooks' start-up cell mounts
# Drive before importing src.config.
DRIVE_DIR = _find_drive_dir()

if IN_COLAB:
    PERSIST_DIR = DRIVE_DIR                    # survives the end of the session
    SOURCE_DIR = DRIVE_DIR                     # where the zip and the CSVs are
    DATA_ROOT = Path("/content/plantnet20")    # the session's local disk: fast
else:
    # On a personal computer: copy the zip and the CSVs from the Drive folder to data/raw/.
    PERSIST_DIR = ROOT
    SOURCE_DIR = ROOT / "data" / "raw"
    DATA_ROOT = ROOT / "data" / "raw" / "plantnet20"

DATA_ZIP = SOURCE_DIR / "plantnet20_v1.zip"            # images/<split>/<0004>/<PN_hash>.jpg
SELECTION_CSV = SOURCE_DIR / "selection.csv"           # one row per image of the subset
METADATA_CSV = SOURCE_DIR / "plantnet300K_metadata.csv"  # full dataset
SPECIES_CSV = SOURCE_DIR / "species_metadata.csv"
IMAGES_DIR = DATA_ROOT / "images"                      # <split>/<0004>/ inside this folder

MODELS_DIR = PERSIST_DIR / "models"
CHECKPOINTS_DIR = PERSIST_DIR / "checkpoints"
LOGS_DIR = PERSIST_DIR / "logs"
FIGURES_DIR = PERSIST_DIR / "results" / "figures"
TABLES_DIR = PERSIST_DIR / "results" / "tables"
EXPERIMENTS_CSV = PERSIST_DIR / "experiments.csv"      # one row per run (src/experiments.py)

# Note (R1 review, 02/12/2026): a second `DRIVE_DIR = Path(".../MyDrive/plantnet_dlnn26")`
# used to sit here and overrode _find_drive_dir(), which broke setup() for members who
# reach the folder through a Drive shortcut. It was removed; see DECISIONS.md, "Review of R1".

SEED = 42
IMG_SIZE = 224          # pretrained models (D2.4); from-scratch CNNs set their own size (D3.6)
BATCH_SIZE = 32
NUM_CLASSES = len(SPECIES)
