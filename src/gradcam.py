"""Grad-CAM for our models (roadmap task 4.4; CNN sl. 115-124; class script GRAD_CAM.py).

Why not GRAD_CAM.py as it is: the class script takes `block5_conv3` straight from a VGG16
model. In our feature-extraction and fine-tuned models, VGG16 is a model *nested* inside
ours (build_feature_extractor), so `model.get_layer("block5_conv3")` does not exist at the
top level. This module runs the model in three parts, so the gradient reaches the last
convolution of the nested base:

    image -> [augmentation (inactive) -> Preprocess]  -> base: (block5_conv3, base output)
          -> head (Flatten/GAP, Dense, Dropout, softmax) -> class score

Same method as the class: gradient of the class score w.r.t. the last conv feature map,
averaged per channel, weighted sum of the channels, ReLU, scaled to [0, 1].

Assumption: the layers after the base form a single chain (true for both heads of
build_feature_extractor). Not run yet on a trained model (06/12): check it on the first
VGG16 checkpoint before using it in the report.
"""
import numpy as np

from src.models import find_base

LAST_CONV = {'vgg16': 'block5_conv3', 'mobilenetv2': 'Conv_1'}


def grad_cam(model, image, base='vgg16', class_index=None, layer=None):
    """Heatmap (h x w, values 0-1) of where the model looks for `class_index`.

    image: one uint8 or float array (img_size, img_size, 3), 0-255, as make_datasets gives.
    class_index: the class to explain; default = the predicted class.
    Returns (heatmap, class_index, probabilities).
    """
    import keras
    import tensorflow as tf

    conv_base = find_base(model)
    layer = layer or LAST_CONV[base]
    inner = keras.Model(conv_base.inputs,
                        [conv_base.get_layer(layer).output, conv_base.output])
    idx = model.layers.index(conv_base)
    before = model.layers[1:idx]          # augmentation (no-op at inference), Preprocess
    after = model.layers[idx + 1:]        # the head

    x = tf.convert_to_tensor(np.asarray(image, dtype='float32')[None])
    for lyr in before:
        x = lyr(x, training=False)
    with tf.GradientTape() as tape:
        # Watch the input, not conv_out: with a frozen base no variable is trainable, so
        # the tape only records the ops downstream of a watched tensor, and conv_out ->
        # base output must be recorded for the gradient to exist.
        tape.watch(x)
        conv_out, y = inner(x, training=False)
        for lyr in after:
            y = lyr(y, training=False)
        probs = y[0]
        if class_index is None:
            class_index = int(tf.argmax(probs))
        score = probs[class_index]
    grads = tape.gradient(score, conv_out)[0]               # (h, w, channels)
    weights = tf.reduce_mean(grads, axis=(0, 1))            # one weight per channel
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), class_index, probs.numpy()


def overlay(image, heatmap, alpha=0.4):
    """The heatmap resized to the image and blended over it (for plotting)."""
    import matplotlib
    import tensorflow as tf

    h, w = image.shape[:2]
    hm = tf.image.resize(heatmap[..., None], (h, w)).numpy()[..., 0]
    colored = matplotlib.colormaps['jet'](hm)[..., :3] * 255
    return np.clip(colored * alpha + np.asarray(image, dtype='float32') * (1 - alpha), 0, 255).astype('uint8')
