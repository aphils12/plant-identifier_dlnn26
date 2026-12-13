"""CNNs trained from scratch and classifiers built on pre-trained networks.
Each model applies its own scaling to RGB images with pixel values from 0 to 255.

Sources: from scratch, Rescaling(1/255) [CNN sl. 95]; pretrained, the base's own
preprocess_input and no /255 [CNN sl. 117]. build_baseline_cnn reproduces commit be29902 of
02_baseline_cnn.ipynb (R1 review, 02/12/2026).
"""
import keras
from keras import layers, regularizers

from src import config

# Data augmentation (D2.2)
# Random* layers are only active in training (model.fit), never in predict/evaluate.


def light_augmentation():
    """Randomly flip, rotate and zoom training images. A tenth of a turn is 36 degrees."""
    return keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.2),
    ], name='light_augmentation')


def class_augmentation():
    """Use the classroom transformations except for shear.
    Translations can move the image by up to 20% of its width or height.

    Source: CNN sl. 108 (ImageDataGenerator transforms); D2.2.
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


# Phase 2 networks (reference runs)


def build_baseline_cnn(img_size=180, num_classes=config.NUM_CLASSES, name='baseline_cnn'):
    """Build the reference CNN with five convolutions and no hidden dense layer."""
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
    """Build the four-block CNN from class. The regularize flag controls both
    augmentation and dropout, so this comparison measures their combined effect.

    Source: CNN sl. 107 (the class network); D3.15 (ablation).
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


# 3.1b Changing one setting at a time in the classroom CNN


def build_class_variant(img_size=150, blocks='class', dense=512, augmentation='light',
                        num_classes=config.NUM_CLASSES, name='class_variant'):
    """Vary the convolutional blocks, hidden layer or augmentation in the classroom CNN.
    Set dense to zero to connect the flattened features directly to the output.

    Source: CNN sl. 107; D3.15 (class_cnn_light and one change at a time).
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


# 3.1 Regularisation in the reference CNN


def build_own_cnn(img_size=180, l2=0.0, dropout=0.5, augmentation='light',
                  num_classes=config.NUM_CLASSES, name='own_cnn'):
    """Vary L2 regularisation, dropout and augmentation in the reference CNN.
    The defaults reproduce the reference architecture.

    Source: L2 class value 0.001, MLF sl. 27-29.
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


# 3.2 Feature extraction with a pre-trained network

PRETRAINED = {
    # name: (constructor, preprocess_input, default head)
    'vgg16': (keras.applications.VGG16, keras.applications.vgg16.preprocess_input, 'flatten'),
    'mobilenetv2': (keras.applications.MobileNetV2,
                    keras.applications.mobilenet_v2.preprocess_input, 'gap'),
}


@keras.saving.register_keras_serializable(package='plantnet')
class Preprocess(layers.Layer):
    """Apply the input scaling expected by the chosen ImageNet model.
    Import src.models before loading a saved model so Keras recognises this layer."""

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
    """Train a classifier on features from a frozen VGG16 or MobileNetV2 network.
    The flatten option includes a hidden dense layer. Global average pooling
    uses one value per channel and omits that layer, reducing the parameter count.

    Sources: CNN sl. 110-113 (feature extraction); VGG16 is the class network,
    used by GRAD_CAM.py; head defaults, DECISIONS D3.9.
    """
    make_base, _, default_head = PRETRAINED[base]
    head = head or default_head
    conv_base = make_base(include_top=False, weights=weights, input_shape=(img_size, img_size, 3))
    # Keep the ImageNet weights fixed while the new classifier learns.
    conv_base.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = _augment(inputs, augmentation)
    x = Preprocess(base, name='preprocess')(x)
    # Keep batch normalisation statistics fixed during fine-tuning.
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


# Fine-tuning starts from the classifier trained on frozen features.

# Start at the first layer of the last block in each network.
FINE_TUNE_FROM = {
    'vgg16': 'block5_conv1',           # block 5 = the last 3 convolutions (~7.1 M weights)
    'mobilenetv2': 'block_16_expand',  # the last inverted-residual block + Conv_1
}


def find_base(model):
    """Find the pre-trained network. The augmentation layers also form a nested
    Keras model, so we exclude them by name."""
    bases = [layer for layer in model.layers if isinstance(layer, keras.Model)
             and not layer.name.endswith('_augmentation')]
    if len(bases) != 1:
        raise ValueError(f'expected one nested base model, found {[b.name for b in bases]}')
    return bases[0]


def prepare_fine_tuning(model, base='vgg16', unfreeze_from=None, learning_rate=1e-5):
    """Train the classifier and the layers starting at unfreeze_from.
    By default only the last block of the base is unfrozen. A low learning rate
    limits changes to the pre-trained weights.

    Sources: CNN sl. 111-113 (feature extraction first, fine-tuning second), CNN sl.
    112-113 (top block only); D3.10. Learning rate 1e-5: [Inferred: standard practice, not on the slides].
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
    # Recompile after changing which layers can learn.
    model.compile(optimizer=keras.optimizers.RMSprop(learning_rate),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy', keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top5')])
    return model


def count_params(model):
    """Count all parameters and the subset that training can update.

    Source: D1.4 (efficiency table).
    """
    trainable = sum(int(keras.ops.size(w)) for w in model.trainable_weights)
    return {'params': model.count_params(), 'trainable_params': trainable}
