"""Architectures: the phase 2 CNNs, the own model with regularization (3.1) and
feature extraction with a pretrained base (3.2).

All models take uint8 images (0-255) from src.data.make_datasets and do their own
scaling, so the same pipeline serves every model:
- from scratch: Rescaling(1/255)                       [CNN sl. 95]
- pretrained:   the base's own preprocess_input, no /255 [CNN sl. 117]

The last Dense layer is always float32, so the models also work with mixed precision.

Phase 2 builders reproduce the networks exactly as they were trained (R1 review,
02/12/2026): `build_baseline_cnn` comes from commit be29902 of 02_baseline_cnn.ipynb,
`build_class_cnn` from the current version of that notebook.
"""
import keras
from keras import layers, regularizers

from src import config

# --- Data augmentation (D2.2) -------------------------------------------------
# Random* layers are only active in training (model.fit), never in predict/evaluate.


def light_augmentation():
    """The `baseline_cnn` augmentation: the reference since D2.2 (closed 02/12).

    RandomRotation takes a fraction of a full turn: 0.1 = up to ±36°, close to the class's
    ±40°. Zoom (0.2) and flip are the same as the class's. What makes it "light" is that it
    has no shifts (the class moves the image up to 20% sideways and up/down) and fills
    the empty corners by reflection instead of repeating the edge pixels.
    """
    return keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.2),
    ], name='light_augmentation')


def class_augmentation():
    """The class's ImageDataGenerator transforms (CNN sl. 108), without shear (D2.2).

    Up to ±40° rotation, shifts up to 20%, zoom 0.2, flip; empty corners filled with the
    nearest edge pixels. Differs from light_augmentation mainly by the shifts.
    """
    return keras.Sequential([
        layers.RandomRotation(40 / 360, fill_mode='nearest'),
        layers.RandomTranslation(0.2, 0.2, fill_mode='nearest'),
        layers.RandomZoom(0.2, fill_mode='nearest'),
        layers.RandomFlip('horizontal'),
    ], name='class_augmentation')


AUGMENTATIONS = {'light': light_augmentation, 'class': class_augmentation, 'none': None}


def _augment(x, augmentation):
    make = AUGMENTATIONS[augmentation]
    return make()(x) if make else x


# --- Phase 2 networks (reference runs) ------------------------------------------


def build_baseline_cnn(img_size=180, num_classes=config.NUM_CLASSES, name='baseline_cnn'):
    """`baseline_cnn`, exactly as trained on 30/11 (val macro-F1 0.662 at 180 px).

    5 convolutions (32-64-128-256-256), 4 max-pooling layers, Flatten, Dropout(0.5),
    softmax. Light augmentation. Compile with RMSprop at the Keras default (1e-3).
    """
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = light_augmentation()(inputs)
    x = layers.Rescaling(1. / 255)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, activation='relu')(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(256, 3, activation='relu')(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)
    return keras.Model(inputs, outputs, name=name)


def build_class_cnn(img_size=150, regularize=True, num_classes=config.NUM_CLASSES, name=None):
    """The class network (CNN sl. 107): `class_cnn` (regularize=True) or `class_cnn_noreg`.

    Conv 32-64-128-128 with max pooling, Flatten, Dropout(0.5) if regularize, Dense(512),
    softmax. Class augmentation if regularize. Compile with RMSprop(1e-4).
    """
    name = name or ('class_cnn' if regularize else 'class_cnn_noreg')
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = class_augmentation()(inputs) if regularize else inputs
    x = layers.Rescaling(1. / 255)(x)
    for filters in (32, 64, 128, 128):
        x = layers.Conv2D(filters, 3, activation='relu')(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    if regularize:
        x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)
    return keras.Model(inputs, outputs, name=name)


# --- 3.1b Ablation: class CNN -> baseline_cnn, one change at a time (D3.15) ------------


def build_class_variant(img_size=150, blocks='class', dense=512, augmentation='light',
                        num_classes=config.NUM_CLASSES, name='class_variant'):
    """The class CNN (CNN sl. 107) with each of baseline_cnn's deviations as a switch.

    Defaults = the class network with light augmentation (`class_cnn_light`, D3.15):
      blocks='class': Conv 32-64-128-128, each followed by 2x2 max pooling
      blocks='own':   Conv 32-64-128-256 with pooling + Conv 256 without (baseline_cnn's stack)
      dense=512:      Flatten -> Dropout(0.5) -> Dense(512) -> softmax  (class head)
      dense=0:        Flatten -> Dropout(0.5) -> softmax                (baseline_cnn's head)
    With img_size=180, blocks='own', dense=0 it is the same network as build_baseline_cnn
    (1,229,396 parameters). The learning rate and schedule are set at compile/fit time.
    Existing builders are untouched, so the phase 2 and 3.1 runs stay reproducible.
    """
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = _augment(inputs, augmentation)
    x = layers.Rescaling(1. / 255)(x)
    if blocks == 'class':
        for filters in (32, 64, 128, 128):
            x = layers.Conv2D(filters, 3, activation='relu')(x)
            x = layers.MaxPooling2D(2)(x)
    elif blocks == 'own':
        for filters in (32, 64, 128, 256):
            x = layers.Conv2D(filters, 3, activation='relu')(x)
            x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(256, 3, activation='relu')(x)
    else:
        raise ValueError(f"blocks must be 'class' or 'own', not {blocks!r}")
    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)
    if dense:
        x = layers.Dense(dense, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)
    return keras.Model(inputs, outputs, name=name)


# --- 3.1 Own model with regularization (R2) -----------------------------------------


def build_own_cnn(img_size=180, l2=0.0, dropout=0.5, augmentation='light',
                  num_classes=config.NUM_CLASSES, name='own_cnn'):
    """`baseline_cnn` with the class's regularizers as parameters (roadmap task 3.1).

    With the defaults (l2=0, dropout=0.5, light augmentation) it is the same network as
    `build_baseline_cnn`, so each run changes one thing against that reference.
    l2: weight decay on every Conv2D and Dense kernel (class value: 0.001, MLF sl. 27-29).
    """
    reg = regularizers.l2(l2) if l2 else None
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = _augment(inputs, augmentation)
    x = layers.Rescaling(1. / 255)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, activation='relu', kernel_regularizer=reg)(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(256, 3, activation='relu', kernel_regularizer=reg)(x)
    x = layers.Flatten()(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32',
                           kernel_regularizer=reg)(x)
    return keras.Model(inputs, outputs, name=name)


# --- 3.2 Feature extraction with a pretrained base (R2) ------------------------------

PRETRAINED = {
    # name: (constructor, preprocess_input, default head)
    'vgg16': (keras.applications.VGG16, keras.applications.vgg16.preprocess_input, 'flatten'),
    'mobilenetv2': (keras.applications.MobileNetV2,
                    keras.applications.mobilenet_v2.preprocess_input, 'gap'),
}


@keras.saving.register_keras_serializable(package='plantnet')
class Preprocess(layers.Layer):
    """Applies the pretrained base's own preprocess_input inside the model.

    A named layer (not a Lambda) so that .keras checkpoints load without safe_mode=False.
    Import src.models before keras.models.load_model so the layer is registered.
    """

    def __init__(self, base='vgg16', **kwargs):
        super().__init__(**kwargs)
        self.base = base

    def call(self, x):
        return PRETRAINED[self.base][1](keras.ops.cast(x, 'float32'))

    def get_config(self):
        return {**super().get_config(), 'base': self.base}


def build_feature_extractor(base='vgg16', img_size=config.IMG_SIZE, head=None, dense=256,
                            dropout=0.5, augmentation='light', weights='imagenet',
                            num_classes=config.NUM_CLASSES, name=None):
    """Frozen ImageNet base + new classifier (roadmap task 3.2; CNN sl. 110-113).

    base: 'vgg16' (the class network, used by GRAD_CAM.py) or 'mobilenetv2' (light).
    head: 'flatten' = Flatten -> Dense(dense) -> Dropout -> softmax, as in class;
          'gap'     = GlobalAveragePooling2D -> Dropout -> softmax (Flatten on MobileNetV2's
                      7x7x1280 output would put ~16 M weights in the first Dense layer).
          Default: 'flatten' for vgg16, 'gap' for mobilenetv2 (DECISIONS D3.9).
    The base is frozen and called with training=False, so its BatchNormalization layers
    (MobileNetV2) stay in inference mode. Fine-tuning (task 3.3) is R3's and unfreezes
    the top layers of `model.get_layer(base)` later.
    """
    make_base, _, default_head = PRETRAINED[base]
    head = head or default_head
    conv_base = make_base(include_top=False, weights=weights, input_shape=(img_size, img_size, 3))
    conv_base.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = _augment(inputs, augmentation)
    x = Preprocess(base, name='preprocess')(x)
    x = conv_base(x, training=False)
    if head == 'flatten':
        x = layers.Flatten()(x)
        x = layers.Dense(dense, activation='relu')(x)
        x = layers.Dropout(dropout)(x)
    elif head == 'gap':
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(dropout)(x)
    else:
        raise ValueError(f'unknown head {head!r}: use "flatten" or "gap"')
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)
    return keras.Model(inputs, outputs, name=name or f'fe_{base}_{img_size}')


# --- 3.3 Fine-tuning (R3) -------------------------------------------------------------
# Proposal D3.10 (open, roadmap vote). Starts from the best 3.2 checkpoint, never from
# scratch: feature extraction first, fine-tuning second (CNN sl. 111-113).

# First layer to unfreeze, per base: only the top block, as in class (CNN sl. 112-113).
FINE_TUNE_FROM = {
    'vgg16': 'block5_conv1',           # block 5 = the last 3 convolutions (~7.1 M weights)
    'mobilenetv2': 'block_16_expand',  # the last inverted-residual block + Conv_1
}


def find_base(model):
    """The pretrained base nested inside a feature-extraction model (a keras.Model layer).

    The augmentation block is also a nested keras.Sequential (a keras.Model), named
    'light_augmentation' or 'class_augmentation', so it is skipped (bug found 13/12 on the
    first 3.3 run: 'expected one nested base model, found [light_augmentation, vgg16]').
    """
    bases = [layer for layer in model.layers if isinstance(layer, keras.Model)
             and not layer.name.endswith('_augmentation')]
    if len(bases) != 1:
        raise ValueError(f'expected one nested base model, found {[b.name for b in bases]}')
    return bases[0]


def prepare_fine_tuning(model, base='vgg16', unfreeze_from=None, learning_rate=1e-5):
    """Unfreeze the top block of the pretrained base and recompile with a low learning rate.

    - Layers from `unfreeze_from` (default FINE_TUNE_FROM[base]) to the end of the base
      become trainable; everything below stays frozen.
    - BatchNormalization layers stay frozen. The base was called with training=False in
      build_feature_extractor, so they also stay in inference mode (only matters for
      MobileNetV2; VGG16 has none).
    - learning_rate 1e-5 = 1/10 of the feature-extraction rate (1e-4). Low, so the
      pretrained weights are adjusted, not destroyed [Inferred: standard practice, not on
      the slides]. Same optimizer (RMSprop) as 3.2, so only the unfrozen
      layers and the rate change.
    Returns the model, recompiled. Call count_params(model) to check the trainable count.
    """
    conv_base = find_base(model)
    first = unfreeze_from or FINE_TUNE_FROM[base]
    names = [layer.name for layer in conv_base.layers]
    if first not in names:
        raise ValueError(f'{first!r} is not a layer of {conv_base.name}')
    conv_base.trainable = True
    unfreeze = False
    for layer in conv_base.layers:
        unfreeze = unfreeze or layer.name == first
        layer.trainable = unfreeze and not isinstance(layer, layers.BatchNormalization)
    model.compile(optimizer=keras.optimizers.RMSprop(learning_rate),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy', keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top5')])
    return model


def count_params(model):
    """Total and trainable parameters, for the efficiency table (D1.4)."""
    trainable = sum(int(keras.ops.size(w)) for w in model.trainable_weights)
    return {'params': model.count_params(), 'trainable_params': trainable}
