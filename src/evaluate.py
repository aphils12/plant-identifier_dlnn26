"""Compare models on validation data and evaluate the selected model on the test set.

Sources: D1.4 (the metrics); D1.5 (sister species = label i ^ 1; flower vs leaf).
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score


def predict(model, ds):
    """Return class probabilities and average milliseconds per image across the split.
    This timing includes the first batch and depends on the batch size."""
    start = time.time()
    probs = model.predict(ds, verbose=0)
    infer_ms = (time.time() - start) / len(probs) * 1000
    return probs, infer_ms


def metrics(y_true, probs, num_classes=None):
    """Accuracy gives each image equal weight. Macro-F1 averages F1 across species.
    Top-five accuracy counts a match anywhere in the five highest scores.
    sister_error_share is the fraction of mistakes involving the other species in the same genus."""
    y_true = np.asarray(y_true)
    num_classes = num_classes or probs.shape[1]
    y_pred = probs.argmax(axis=1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    wrong = y_pred != y_true
    # Flipping the last bit swaps the labels in each pair (0 and 1, 2 and 3, etc.).
    sister = wrong & (y_pred == (y_true ^ 1))
    return {
        'accuracy': float((y_pred == y_true).mean()),
        'macro_f1': float(f1_score(y_true, y_pred, labels=range(num_classes), average='macro')),
        'top5': float(np.mean([t in p for t, p in zip(y_true, top5)])),
        'errors': int(wrong.sum()),
        'sister_error_share': float(sister.sum() / wrong.sum()) if wrong.any() else 0.0,
    }


def evaluate(model, ds, frame, class_names, split='val'):
    """Match predictions to the rows in frame, in the same order.
    Species are listed from lowest to highest F1. For each plant organ, mean
    is the accuracy and count is the number of photographs behind it.

    Source: D1.4.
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


# Model size and prediction time


def file_size_mb(path):
    """Size of the saved Keras model in MB."""
    import os
    return round(os.path.getsize(path) / 1e6, 2)


def latency_ms(model, img_size, batch_size=1, repeats=50, warmup=5):
    """Measure median prediction time in milliseconds for one batch after warm-up.
    Use batch_size=1 for single images and the same hardware for all models.

    Source: D3.12 (latency of every candidate measured in one session, task 3.5).
    """
    x = np.random.randint(0, 256, (batch_size, img_size, img_size, 3)).astype('uint8')
    for _ in range(warmup):
        model.predict_on_batch(x)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_on_batch(x)
        times.append((time.perf_counter() - start) * 1000)
    return round(float(np.median(times)), 2)


# Final test evaluation


def final_test_evaluation(model, run_name, img_size, out_dir=None, force=False):
    """Score the full test set and a subset using the same predictions.
    The JSON file records both scores and blocks another run under the same name.
    The CSV files contain species F1, accuracy by organ and the full confusion matrix.
    Reserve force=True for recovery after a crash before inspecting the results.

    Source: D3.11. If force=True is ever used, write in DECISIONS.md why it was used.
    """
    import json
    from pathlib import Path

    from src import config
    from src.data import class_names, load_selection, make_datasets, seen_photographer

    out_dir = Path(out_dir or config.TABLES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f'TEST_{run_name}.json'
    if marker.exists() and not force:
        raise RuntimeError(f'{marker} exists: the test set was already evaluated for this model. '
                           'It is used once (MLF sl. 7; D3.11); read the saved results instead.')

    sel = load_selection()
    ds = make_datasets(img_size=img_size, splits=('test',), sel=sel, allow_test=True)
    frame = ds.frames['test']
    names = class_names(sel)
    res = evaluate(model, ds['test'], frame, names, split='test')
    probs, y = res['probs'], frame['label'].values
    # An author may still appear in training for a different species.
    new = ~seen_photographer(sel, frame).values
    res_new = metrics(y[new], probs[new], num_classes=len(names))
    y_pred = probs.argmax(axis=1)

    keys = ['accuracy', 'macro_f1', 'top5', 'sister_error_share']
    out = {'run': run_name, 'img_size': img_size, 'date': time.strftime('%Y-%m-%d %H:%M'),
           'all': {k: round(res[k], 4) for k in keys} | {'n': int(len(y))},
           'new_photographers': {k: round(res_new[k], 4) for k in keys} | {'n': int(new.sum())},
           'infer_ms': res['infer_ms'], 'params': res['params']}
    marker.write_text(json.dumps(out, indent=2))

    f1 = lambda m: f1_score(y[m], y_pred[m], labels=range(len(names)), average=None)
    everyone = np.ones(len(y), bool)
    pd.DataFrame({'species': names, 'f1_all': f1(everyone), 'f1_new_photographers': f1(new)}) \
        .round(4).to_csv(out_dir / f'TEST_{run_name}_species.csv', index=False)
    correct = pd.Series(y_pred == y, index=frame.index)
    pd.concat({'all': correct.groupby(frame['organ']).agg(['mean', 'count']),
               'new_photographers': correct[new].groupby(frame['organ'][new]).agg(['mean', 'count'])},
              axis=1).round(4).to_csv(out_dir / f'TEST_{run_name}_organ.csv')
    pd.DataFrame(res['confusion'], index=names, columns=names) \
        .to_csv(out_dir / f'TEST_{run_name}_confusion.csv')
    return out


def plot_history(log, title='', path=None):
    """Plot training and validation scores by epoch. Each marker shows the lowest
    validation loss or highest validation score for that panel. A rising validation
    loss alongside a falling training loss can indicate overfitting."""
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
    """Read each row as the true species and each column as the prediction.
    Diagonal counts are correct. Blue outlines mark confusion within a genus.
    Compare counts with the row total when species have different sample sizes.

    Source: D1.5 (sister-species cells, the key error type).
    """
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
