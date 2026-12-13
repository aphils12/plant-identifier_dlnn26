"""Shared settings for local runs and Colab.
Mount Drive before importing this module in Colab so it can locate the shared folder."""
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _in_colab():
    # Some local environments lack the parent google package.
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


IN_COLAB = _in_colab()

# Data (see DECISIONS.md, D1.5)
# Each consecutive pair belongs to one genus. The list order defines the labels.
SPECIES = [4, 3, 112, 225, 84, 171, 200, 202, 190, 15, 11, 406, 47, 46, 60, 186, 35, 243, 310, 366]
TRAIN_CAP = 1000                       # max training photos per species
ORGANS = ["flower", "leaf", "fruit", "habit", "bark"]
SPLITS = ["train", "val", "test"]

# Paths
# The group's shared Drive folder:
# https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG
# Resolve Drive shortcuts by folder ID. The owner can use the folder name.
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


# Mount Drive first so the shared folder is visible.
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

# Training defaults
SEED = 42
IMG_SIZE = 224          # pretrained models (D2.4); from-scratch CNNs set their own size (D3.6)
BATCH_SIZE = 32
NUM_CLASSES = len(SPECIES)
