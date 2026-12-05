"""Metrics (top-1/top-5 accuracy, macro F1, confusion matrix) and efficiency measures.

Same computations as 02_baseline_cnn.ipynb (phase 2), moved here in the R1 review
(02/12/2026) so every phase 3 run is measured the same way (D1.4):
- accuracy, macro-F1 (primary), top-5 accuracy
- share of errors made with the sister species (pair of label i is i ^ 1, D1.5)
- F1 per species and accuracy per organ (flower vs leaf, D1.5)
- inference time per image: one model.predict over the split, batch 32, divided by the
  number of images (includes the first-batch warm-up, as in phase 2), and parameter count

Use it on validation while developing. The test set is evaluated once, at the end (3.6).
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score


def predict(model, ds):
    """Class probabilities for a dataset, and the inference time in ms per image."""
    start = time.time()
    probs = model.predict(ds, verbose=0)
    infer_ms = (time.time() - start) / len(probs) * 1000
    return probs, infer_ms


def metrics(y_true, probs, num_classes=None):
    """Accuracy, macro-F1, top-5 and the sister-species error share."""
    y_true = np.asarray(y_true)
    num_classes = num_classes or probs.shape[1]
    y_pred = probs.argmax(axis=1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    wrong = y_pred != y_true
    sister = wrong & (y_pred == (y_true ^ 1))
    return {
        'accuracy': float((y_pred == y_true).mean()),
        'macro_f1': float(f1_score(y_true, y_pred, labels=range(num_classes), average='macro')),
        'top5': float(np.mean([t in p for t, p in zip(y_true, top5)])),
        'errors': int(wrong.sum()),
        'sister_error_share': float(sister.sum() / wrong.sum()) if wrong.any() else 0.0,
    }


def evaluate(model, ds, frame, class_names, split='val'):
    """Everything D1.4 asks for, on one split. `frame` is make_datasets(...).frames[split].

    Returns a dict with the scalar metrics, plus 'per_species_f1' (Series), 'per_organ'
    (DataFrame) and 'confusion' (array) for the error analysis.
    """
    probs, infer_ms = predict(model, ds)
    y_true = frame['label'].values
    y_pred = probs.argmax(axis=1)
    res = metrics(y_true, probs, num_classes=len(class_names))
    res['infer_ms'] = round(infer_ms, 3)
    res['params'] = model.count_params()
    res['split'] = split
    res['per_species_f1'] = pd.Series(
        f1_score(y_true, y_pred, labels=range(len(class_names)), average=None),
        index=class_names).sort_values()
    res['per_organ'] = (frame.assign(correct=(y_pred == y_true))
                        .groupby('organ')['correct'].agg(['mean', 'count']))
    res['confusion'] = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    res['probs'] = probs
    return res


def summary(res, digits=3):
    """The scalar metrics as one line of text."""
    keys = ['accuracy', 'macro_f1', 'top5', 'sister_error_share', 'infer_ms', 'params']
    return ' | '.join(f'{k}: {round(res[k], digits) if isinstance(res[k], float) else res[k]}'
                      for k in keys)


def plot_history(log, title='', path=None):
    """Loss, accuracy and top-5 curves from the CSVLogger file (or a History.history dict).

    Style (src/plots.py, IBCS): validation dark (the series that matters), train light grey
    (the reference), direct labels instead of a legend, and the best validation epoch
    highlighted in NOVA blue.
    """
    import matplotlib.pyplot as plt
    from src import plots

    plots.use_style()
    log = pd.DataFrame(log)
    epochs = np.asarray(log['epoch'] + 1 if 'epoch' in log else range(1, len(log) + 1))
    metrics_ = [m for m in ('loss', 'accuracy', 'top5') if m in log]
    fig, axes = plt.subplots(1, len(metrics_), figsize=(4.5 * len(metrics_), 3.4))
    for ax, m in zip(np.atleast_1d(axes), metrics_):
        tr, va = log[m].to_numpy(), log[f'val_{m}'].to_numpy()
        ax.plot(epochs, tr, 'o', color=plots.LIGHT, markersize=3)
        ax.plot(epochs, va, '-', color=plots.DARK, linewidth=1.8)
        plots.label_end(ax, epochs[-1], tr[-1], 'train*', plots.MID)
        plots.label_end(ax, epochs[-1], va[-1], 'validation', plots.DARK)
        best = int(np.argmin(va) if m == 'loss' else np.argmax(va))
        ax.plot(epochs[best], va[best], 'o', color=plots.HIGHLIGHT, markersize=6, zorder=3)
        ax.annotate(f'best {va[best]:.3f}\nepoch {epochs[best]}', xy=(epochs[best], va[best]),
                    xytext=(0, 10 if m == 'loss' else -24), textcoords='offset points',
                    ha='center', color=plots.HIGHLIGHT, fontsize=8)
        ax.set_title(f'{title} | {m}'.strip(' |'))
        ax.set_xlabel('epoch')
        ax.margins(x=0.02)
    fig.text(0.01, -0.02, '* train is measured with augmentation and dropout active',
             fontsize=8, color=plots.AXIS)
    fig.tight_layout()
    if path:
        fig.savefig(path)
    return fig


def plot_confusion(cm, class_names, title='Confusion matrix (validation)', path=None):
    """Counts in greys (IBCS: no rainbow scale); the sister-species cells (label i vs i ^ 1,
    D1.5) are outlined in NOVA blue, because sister errors are the project's key error type."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from src import plots

    plots.use_style()
    fig, ax = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, xticks_rotation=90, colorbar=False, cmap=plots.GREYS)
    for i in range(len(class_names)):
        j = i ^ 1
        if j < len(class_names):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor=plots.HIGHLIGHT, linewidth=2))
    ax.set_title(f'{title}  |  blue: sister species')
    ax.set_xlabel('predicted species')
    ax.set_ylabel('true species')
    fig.tight_layout()
    if path:
        fig.savefig(path)
    return fig
