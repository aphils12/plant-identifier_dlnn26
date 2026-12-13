"""Grad-CAM for nested networks, adapted from the classroom example GRAD_CAM.py.
The selected convolution sits inside the base network. We use its feature maps
and pass the base output through the classifier layers in sequence.

Sources: CNN sl. 115-124; the class script GRAD_CAM.py; roadmap task 4.4.
"""
import numpy as np

from src.models import find_base

LAST_CONV = {'vgg16': 'block5_conv3', 'mobilenetv2': 'Conv_1'}


def grad_cam(model, image, base='vgg16', class_index=None, layer=None):
    """Return the heatmap, class index and probabilities for one RGB image (0 to 255).
    The default class is the predicted species. Higher values
    indicate stronger positive contributions to that score within this image."""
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
        # Track the input so gradients also pass through a frozen network.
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
    # Keep positive contributions and scale each heatmap separately.
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), class_index, probs.numpy()


def overlay(image, heatmap, alpha=0.4):
    """Resize the heatmap and blend it with the original photograph."""
    import matplotlib
    import tensorflow as tf

    h, w = image.shape[:2]
    hm = tf.image.resize(heatmap[..., None], (h, w)).numpy()[..., 0]
    colored = matplotlib.colormaps['jet'](hm)[..., :3] * 255
    return np.clip(colored * alpha + np.asarray(image, dtype='float32') * (1 - alpha), 0, 255).astype('uint8')
