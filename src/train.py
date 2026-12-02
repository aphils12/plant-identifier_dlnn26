"""Training loop: shared callbacks, with everything saved to Drive when running on Colab."""
import keras

from src import config


def make_callbacks(run_name, monitor="val_loss", mode="min", patience=5, reduce_lr=True):
    """Callbacks shared by all experiments.

    - BackupAndRestore: if the Colab session drops, running the same
      `model.fit` again with the same `run_name` resumes from the last complete epoch.
    - ModelCheckpoint: saves the best model (by validation) to models/<run>.keras.
    - CSVLogger: per-epoch metrics in logs/<run>.csv (append, so it survives resumes).
    - EarlyStopping and ReduceLROnPlateau.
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
