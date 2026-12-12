"""Training loop: shared callbacks, with everything saved to Drive when running on Colab.

`make_callbacks` is the one callback helper for every new run (D2.6). The older
`src.callbacks.get_callbacks` is kept only so the phase 2 runs in 02_baseline_cnn.ipynb
stay reproducible.
"""
import keras

from src import config


def make_callbacks(run_name, monitor="val_loss", mode="min", patience=10, reduce_lr=True,
                   lr_patience=3, lr_factor=0.5):
    """Callbacks shared by all experiments.

    - BackupAndRestore: if the Colab session drops, running the same
      `model.fit` again with the same `run_name` resumes from the last complete epoch.
    - ModelCheckpoint: saves the best model (by validation) to models/<run>.keras.
    - CSVLogger: per-epoch metrics in logs/<run>.csv (append, so it survives resumes).
    - EarlyStopping (restore_best_weights) and, if reduce_lr, ReduceLROnPlateau.

    The defaults (patience 10, ReduceLROnPlateau factor 0.5 with patience 3) are the ones
    `baseline_cnn` was trained with, so a run that changes one thing compares cleanly with
    it. The class CNN runs used patience=15 and reduce_lr=False (DECISIONS, phase 2).
    """
    for d in (config.CHECKPOINTS_DIR, config.MODELS_DIR, config.LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    cbs = [
        keras.callbacks.BackupAndRestore(str(config.CHECKPOINTS_DIR / run_name)),
        keras.callbacks.ModelCheckpoint(str(config.MODELS_DIR / f"{run_name}.keras"),
                                        monitor=monitor, mode=mode, save_best_only=True),
    ]
    # ReduceLROnPlateau writes the current rate into the epoch's logs, so it must come
    # before CSVLogger for the log to get a learning_rate column. It changes no result:
    # callbacks run in list order and none of the others reads the rate.
    if reduce_lr:
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode=mode,
                                                     factor=lr_factor, patience=lr_patience))
    cbs += [
        keras.callbacks.CSVLogger(str(config.LOGS_DIR / f"{run_name}.csv"), append=True),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience,
                                      restore_best_weights=True),
    ]
    return cbs
