"""Callbacks for saving, resuming and monitoring training.

Source: D2.6 (make_callbacks is the one callback helper).
"""
import keras

from src import config


def make_callbacks(run_name, monitor="val_loss", mode="min", patience=10, reduce_lr=True,
                   lr_patience=3, lr_factor=0.5):
    """Use a distinct run_name for each experiment. Reuse it to resume a backup.
    By default, the model with the lowest validation loss is saved. Its epoch
    may differ from the one with the highest validation accuracy.
    The CSV log keeps one row per epoch, including earlier training sessions.

    Source: DECISIONS, phase 2 (the class CNN runs used patience=15 and reduce_lr=False).
    """
    for d in (config.CHECKPOINTS_DIR, config.MODELS_DIR, config.LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    cbs = [
        keras.callbacks.BackupAndRestore(str(config.CHECKPOINTS_DIR / run_name)),
        keras.callbacks.ModelCheckpoint(str(config.MODELS_DIR / f"{run_name}.keras"),
                                        monitor=monitor, mode=mode, save_best_only=True),
    ]
    # Put the learning rate in the epoch log before CSVLogger writes it.
    if reduce_lr:
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode=mode,
                                                     factor=lr_factor, patience=lr_patience))
    # By default, ten epochs without improvement trigger early stopping.
    cbs += [
        keras.callbacks.CSVLogger(str(config.LOGS_DIR / f"{run_name}.csv"), append=True),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience,
                                      restore_best_weights=True),
    ]
    return cbs
