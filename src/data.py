"""Carregamento do subconjunto plantnet20 e pipeline tf.data.

O subconjunto (20 espécies, 34 378 imagens) foi gerado a 23/11/2026 pelo
notebook 00_download_data.ipynb e está na pasta do grupo no Drive:
- plantnet20_v1.zip: images/<split>/<species_id com 4 dígitos>/<PN_hash>.jpg
- selection.csv: uma linha por imagem (species_id, organ, author, split, path, ...)
"""
import pandas as pd

from src import config


def class_names(species=None):
    """Nomes das pastas das espécies, na ordem dos índices das classes (0..N-1)."""
    return [f"{s:04d}" for s in sorted(species or config.SPECIES)]


def load_selection(path=None, data_root=None):
    """selection.csv com uma coluna `file` (caminho completo de cada imagem).

    Inclui author e organ, para a análise de erros (ex.: teste só com
    fotógrafos novos, flor vs. folha).
    """
    sel = pd.read_csv(path or config.SELECTION_CSV)
    sel["file"] = [str((data_root or config.DATA_ROOT) / p) for p in sel["path"]]
    return sel


def make_datasets(img_size=None, batch_size=None, splits=("train", "val"), seed=None,
                  crop_to_aspect_ratio=False, images_dir=None):
    """Um tf.data.Dataset por split, com labels inteiros 0..N-1.

    As imagens chegam com valores 0-255 (float32): a normalização fica a cargo
    do modelo (camada Rescaling ou o preprocess_input do modelo pré-treinado).
    Só o treino é baralhado. Não se usa cache() em memória: 20 000 imagens a
    224x224 ocupariam ~12 GB de RAM, mais do que o Colab gratuito tem.
    """
    import tensorflow as tf

    images_dir = images_dir or config.IMAGES_DIR
    img_size = img_size or config.IMG_SIZE
    batch_size = batch_size or config.BATCH_SIZE
    seed = config.SEED if seed is None else seed

    out = {}
    for split in splits:
        ds = tf.keras.utils.image_dataset_from_directory(
            images_dir / split,
            labels="inferred",
            label_mode="int",
            class_names=class_names(),
            image_size=(img_size, img_size),
            batch_size=batch_size,
            shuffle=(split == "train"),
            seed=seed,
            crop_to_aspect_ratio=crop_to_aspect_ratio,
        )
        out[split] = ds.prefetch(tf.data.AUTOTUNE)
    return out
