"""Grad-CAM for nested networks, adapted from the classroom example GRAD_CAM.py.
The selected convolution sits inside the base network. We use its feature maps
and pass the base output through the classifier layers in sequence.

Sources: CNN slides 115-124 and the classroom implementation in GRAD_CAM.py.
"""
import numpy as np

from src.models import find_base

LAST_CONV = {'vgg16': 'block5_conv3', 'mobilenetv2': 'out_relu'}


def grad_cam(model, image, base='vgg16', class_index=None, layer=None):
    """Return the heatmap, class index and probabilities for one RGB image (0 to 255).
    The default class is the predicted species. Higher values
    indicate stronger positive contributions to that score within this image."""
    import keras
    import tensorflow as tf

    conv_base = find_base(model)
    layer = layer or LAST_CONV[base]
    is_base_output = (layer == conv_base.layers[-1].name)
    inner = None if is_base_output else keras.Model(
        conv_base.inputs, [conv_base.get_layer(layer).output, conv_base.output])
    idx = model.layers.index(conv_base)
    before = model.layers[1:idx]          # augmentation (no-op at inference), Preprocess
    after = model.layers[idx + 1:]        # the head

    x = tf.convert_to_tensor(np.asarray(image, dtype='float32')[None])
    for lyr in before:
        x = lyr(x, training=False)
    with tf.GradientTape() as tape:
        # Track the input so gradients also pass through a frozen network.
        tape.watch(x)
        if is_base_output:
            conv_out = conv_base(x, training=False)
            y = conv_out
        else:
            conv_out, y = inner(x, training=False)
        tape.watch(conv_out)
        for lyr in after[:-1]:
            y = lyr(y, training=False)
        last_layer = after[-1]
        if hasattr(last_layer, 'kernel'):
            # Differentiate pre-softmax logits (Selvaraju et al., 2017) to avoid p=1.0 saturation.
            y_f32 = tf.cast(y, tf.float32)
            logits = tf.matmul(y_f32, tf.cast(last_layer.kernel, tf.float32))
            if getattr(last_layer, 'use_bias', False) and last_layer.bias is not None:
                logits = logits + tf.cast(last_layer.bias, tf.float32)
            probs = tf.nn.softmax(logits[0])
            if class_index is None:
                class_index = int(tf.argmax(probs))
            # Centre logits across classes: invariant under softmax, avoids p=1 saturation and negative logit drift.
            score = logits[0, class_index] - tf.reduce_mean(logits[0])
        else:
            y = last_layer(y, training=False)
            probs = tf.cast(y[0], tf.float32)
            if class_index is None:
                class_index = int(tf.argmax(probs))
            score = probs[class_index]
    grads = tf.cast(tape.gradient(score, conv_out)[0], tf.float32)  # (h, w, channels)
    conv_maps = tf.cast(conv_out[0], tf.float32)
    weights = tf.reduce_mean(grads, axis=(0, 1))            # one weight per channel
    # Keep positive contributions and scale each heatmap separately.
    cam = tf.nn.relu(tf.reduce_sum(conv_maps * weights, axis=-1))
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
