"""Preparação de uma sessão do Google Colab para treinar.

Uso, logo a seguir à célula que monta o Drive e clona o repositório:

    from src.colab import setup
    setup()
"""
import shutil
import subprocess
import sys
import time
import zipfile

from src import config


def check_gpu():
    """Mostra a GPU e as versões. Avisa se a sessão não tem GPU."""
    import tensorflow as tf
    import keras

    gpus = tf.config.list_physical_devices("GPU")
    print(f"Python {sys.version.split()[0]} · TensorFlow {tf.__version__} · Keras {keras.__version__}")
    if gpus:
        try:
            name = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            name = gpus[0].name
        print(f"GPU: {name}")
    else:
        print("AVISO: sessão sem GPU. Runtime > Change runtime type > T4 GPU, e voltar a correr.")
    return bool(gpus)


def copy_data(force=False):
    """Copia o plantnet20_v1.zip (4,7 GB) do Drive para o disco local e descompacta-o.

    Ler milhares de imagens soltas do Drive é muito lento; do disco local da
    sessão é rápido. Só copia uma vez por sessão (marca com um ficheiro .complete).
    """
    done = config.DATA_ROOT / ".complete"
    if done.exists() and not force:
        print(f"Dados já em {config.IMAGES_DIR}")
        return config.IMAGES_DIR
    if not config.DATA_ZIP.exists():
        raise FileNotFoundError(
            f"Não encontrei {config.DATA_ZIP}.\n"
            "Confirma que tens o atalho da pasta partilhada do grupo em 'O meu Drive':\n"
            f"https://drive.google.com/drive/folders/{config.DRIVE_FOLDER_ID}")
    t = time.time()
    config.DATA_ROOT.mkdir(parents=True, exist_ok=True)
    local_zip = config.DATA_ROOT.parent / config.DATA_ZIP.name
    print(f"A copiar {config.DATA_ZIP.name} do Drive (~2-4 min)...")
    shutil.copy(config.DATA_ZIP, local_zip)
    with zipfile.ZipFile(local_zip) as zf:
        zf.extractall(config.DATA_ROOT)
    local_zip.unlink()
    n = sum(1 for _ in config.IMAGES_DIR.rglob("*.jpg"))
    done.write_text(str(n))
    print(f"{n} imagens em {config.IMAGES_DIR} ({time.time() - t:.0f} s)")
    return config.IMAGES_DIR


def set_seeds(seed=None):
    import keras
    keras.utils.set_random_seed(config.SEED if seed is None else seed)


def setup(data=True, mixed_precision=True, seed=None):
    """GPU, seeds, pastas no Drive, dados no disco local e (opcional) mixed precision.

    mixed_precision=True treina em float16 na T4 (perto do dobro da velocidade).
    A última camada do modelo deve então ter dtype="float32".
    """
    if config.IN_COLAB and not config.DRIVE_DIR.exists():
        raise FileNotFoundError(
            f"{config.DRIVE_DIR} não existe. Monta o Drive (drive.mount) e adiciona um atalho "
            "da pasta partilhada do grupo a 'O meu Drive':\n"
            f"https://drive.google.com/drive/folders/{config.DRIVE_FOLDER_ID}")
    print(f"Pasta do grupo no Drive: {config.DRIVE_DIR}")
    gpu = check_gpu()
    set_seeds(seed)
    for d in (config.MODELS_DIR, config.CHECKPOINTS_DIR, config.LOGS_DIR,
              config.FIGURES_DIR, config.TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if mixed_precision and gpu:
        import keras
        keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision: mixed_float16")
    if data:
        copy_data()
    print(f"Resultados e checkpoints em {config.PERSIST_DIR}")
