"""Caminhos e hiperparâmetros partilhados pelo projeto.

Os mesmos nomes servem no computador e no Colab: só muda para onde apontam.
No Colab, tudo o que tem de sobreviver ao fim da sessão (checkpoints, logs,
resultados) fica na pasta do grupo no Google Drive, em DRIVE_DIR. Os dados
(plantnet20_v1.zip e selection.csv) também estão lá, gerados a 23/11/2026
pelo notebook 00_download_data.ipynb.
"""
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IN_COLAB = importlib.util.find_spec("google.colab") is not None

# --- Dados (decisões de 22/11/2026, ver README) ---------------------------
SPECIES = [4, 3, 112, 225, 84, 171, 200, 202, 190, 15, 11, 406, 47, 46, 60, 186, 35, 243, 310, 366]
TRAIN_CAP = 1000                       # máximo de fotos de treino por espécie
ORGANS = ["flower", "leaf", "fruit", "habit", "bark"]
SPLITS = ["train", "val", "test"]

# --- Caminhos ---------------------------------------------------------------
# Pasta partilhada do grupo no Drive:
# https://drive.google.com/drive/folders/1AEL4_KQebMrwBS365X4gTbWgHDHNvXKG
# Cada membro adiciona um atalho para ela em "O meu Drive". O Colab monta os
# atalhos em .shortcut-targets-by-id/<ID>/<nome>, por isso encontra-se pelo ID
# seja qual for o nome. Para a dona da pasta (sem atalho), usa-se o nome.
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


# Só é fiável depois de drive.mount(): a célula de arranque dos notebooks monta
# o Drive antes de importar src.config.
DRIVE_DIR = _find_drive_dir()

if IN_COLAB:
    PERSIST_DIR = DRIVE_DIR                    # sobrevive ao fim da sessão
    SOURCE_DIR = DRIVE_DIR                     # onde estão o zip e os CSV
    DATA_ROOT = Path("/content/plantnet20")    # disco local da sessão: rápido
else:
    # No computador: copiar o zip e os CSV da pasta do Drive para data/raw/.
    PERSIST_DIR = ROOT
    SOURCE_DIR = ROOT / "data" / "raw"
    DATA_ROOT = ROOT / "data" / "raw" / "plantnet20"

DATA_ZIP = SOURCE_DIR / "plantnet20_v1.zip"            # images/<split>/<0004>/<PN_hash>.jpg
SELECTION_CSV = SOURCE_DIR / "selection.csv"           # uma linha por imagem do subconjunto
METADATA_CSV = SOURCE_DIR / "plantnet300K_metadata.csv"  # dataset completo
SPECIES_CSV = SOURCE_DIR / "species_metadata.csv"
IMAGES_DIR = DATA_ROOT / "images"                      # <split>/<0004>/ dentro desta pasta

MODELS_DIR = PERSIST_DIR / "models"
CHECKPOINTS_DIR = PERSIST_DIR / "checkpoints"
LOGS_DIR = PERSIST_DIR / "logs"
FIGURES_DIR = PERSIST_DIR / "results" / "figures"
TABLES_DIR = PERSIST_DIR / "results" / "tables"

# Colab: shared Drive folder and unzipped images (see data/README.md)
DRIVE_DIR = Path("/content/drive/MyDrive/plantnet_dlnn26")
COLAB_DATA = Path("/content/plantnet20")

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = len(SPECIES)
