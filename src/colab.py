"""Prepare a Colab session after mounting Google Drive."""
import shutil
import subprocess
import sys
import time
import zipfile

from src import config


def check_gpu():
    """Print the software versions and return whether a GPU is available."""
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
        print("WARNING: session without GPU. Runtime > Change runtime type > T4 GPU, and run again.")
    return bool(gpus)


def copy_data(force=False):
    """Extract the archive locally to avoid reading each image from Drive.
    The .complete file lets later calls reuse the extracted images."""
    done = config.DATA_ROOT / ".complete"
    if done.exists() and not force:
        print(f"Data already in {config.IMAGES_DIR}")
        return config.IMAGES_DIR
    if not config.DATA_ZIP.exists():
        raise FileNotFoundError(
            f"Could not find {config.DATA_ZIP}.\n"
            "Check that you have a shortcut to the group's shared folder in 'My Drive':\n"
            f"https://drive.google.com/drive/folders/{config.DRIVE_FOLDER_ID}")
    t = time.time()
    config.DATA_ROOT.mkdir(parents=True, exist_ok=True)
    local_zip = config.DATA_ROOT.parent / config.DATA_ZIP.name
    print(f"Copying {config.DATA_ZIP.name} from Drive (~2-4 min)...")
    shutil.copy(config.DATA_ZIP, local_zip)
    with zipfile.ZipFile(local_zip) as zf:
        zf.extractall(config.DATA_ROOT)
    local_zip.unlink()
    n = sum(1 for _ in config.IMAGES_DIR.rglob("*.jpg"))
    done.write_text(str(n))
    print(f"{n} images in {config.IMAGES_DIR} ({time.time() - t:.0f} s)")
    return config.IMAGES_DIR


def set_seeds(seed=None):
    import keras
    # Use the same starting seed across experiments to reduce variation.
    keras.utils.set_random_seed(config.SEED if seed is None else seed)


def setup(data=True, mixed_precision=True, seed=None):
    """Prepare the output folders, random seed and optional local image copy.
    With a GPU, mixed_precision enables float16 calculations. Use the same
    precision setting when comparing training times.

    Source: D3.7 (mixed precision for every compared model, from 12/12).
    """
    if config.IN_COLAB and not config.DRIVE_DIR.exists():
        raise FileNotFoundError(
            f"{config.DRIVE_DIR} does not exist. Mount Drive (drive.mount) and add a shortcut "
            "to the group's shared folder in 'My Drive':\n"
            f"https://drive.google.com/drive/folders/{config.DRIVE_FOLDER_ID}")
    print(f"Group folder on Drive: {config.DRIVE_DIR}")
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
    print(f"Results and checkpoints in {config.PERSIST_DIR}")
