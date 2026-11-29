"""Ciclo de treino: callbacks comuns, com tudo gravado no Drive quando se corre no Colab."""
import keras

from src import config


def make_callbacks(run_name, monitor="val_loss", mode="min", patience=5, reduce_lr=True):
    """Callbacks partilhados por todas as experiências.

    - BackupAndRestore: se a sessão do Colab cair, voltar a correr o mesmo
      `model.fit` com o mesmo `run_name` continua da última época completa.
    - ModelCheckpoint: guarda o melhor modelo (pela validação) em models/<run>.keras.
    - CSVLogger: métricas por época em logs/<run>.csv (append, para sobreviver a retomas).
    - EarlyStopping e ReduceLROnPlateau.
    """
    for d in (config.CHECKPOINTS_DIR, config.MODELS_DIR, config.LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    cbs = [
        keras.callbacks.BackupAndRestore(str(config.CHECKPOINTS_DIR / run_name)),
        keras.callbacks.ModelCheckpoint(str(config.MODELS_DIR / f"{run_name}.keras"),
                                        monitor=monitor, mode=mode, save_best_only=True),
        keras.callbacks.CSVLogger(str(config.LOGS_DIR / f"{run_name}.csv"), append=True),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience,
                                      restore_best_weights=True),
    ]
    if reduce_lr:
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode=mode,
                                                     factor=0.5, patience=max(1, patience // 2)))
    return cbs
