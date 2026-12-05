"""Legacy callbacks, kept only for the phase 2 runs of 02_baseline_cnn.ipynb.

New runs use src.train.make_callbacks (D2.6): same EarlyStopping, ModelCheckpoint and
ReduceLROnPlateau settings by default, plus BackupAndRestore and CSVLogger.
"""
from tensorflow import keras


def get_callbacks(model_path, patience=10, reduce_lr=True):
    # save the best model, stop when val_loss stops improving
    # and, if reduce_lr, lower the learning rate when it gets stuck
    callbacks = [
        keras.callbacks.ModelCheckpoint(model_path, monitor='val_loss', save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
    ]
    if reduce_lr:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3))
    return callbacks
