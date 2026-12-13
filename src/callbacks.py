"""Training callbacks for the original CNN experiments. Later runs use src.train.

Source: D2.6 (one callback helper, src.train.make_callbacks).
"""
from tensorflow import keras


def get_callbacks(model_path, patience=10, reduce_lr=True):
    # Restore the weights from the epoch with the lowest validation loss.
    callbacks = [
        keras.callbacks.ModelCheckpoint(model_path, monitor='val_loss', save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
    ]
    if reduce_lr:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3))
    return callbacks
