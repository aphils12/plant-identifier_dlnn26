# 2. Evaluation measures and validation protocol

## Metrics

While training is nearly balanced, the official validation and test sets keep natural class imbalance (111 to 766 test photographs per species). Overall accuracy would weight common species nearly seven times more than rarer ones. Our primary metric is therefore **macro-F1**, which gives every species equal weight.

We pair macro-F1 with four supporting measures:
- **Top-1 and top-5 accuracy:** top-5 tests whether the right species appears in a short suggestion list. Random guessing gives a common-sense baseline of **5.0% top-1** (1/20) and **25.0% top-5** (5/20).
- **Sister-species error share:** the share of mistakes where the model predicts the other species in the same genus, compared with **5.3%** (1/19) by chance.
- **Per-organ accuracy (flowers vs. leaves):** organ labels are never given to the model—preventing shortcuts such as *Tradescantia zebrina* being 95% leaves—and are used only to analyse errors.
- **Efficiency:** total parameters, saved model file size (MB), and inference speed (single-image batch-1 median latency and batch-32 throughput in ms per image) measured in one Colab Tesla T4 session. These speeds measure relative GPU cost across models, not smartphone latency.

## Leakage control and selection rules

Pl@ntNet-300K's official split keeps every multi-photo plant observation in one split, giving **zero image or observation leakage**. However, metadata checks showed a partial photographer overlap: **10.6%** of test photographs (766 of 7,250) came from authors who photographed the same species in training (no single author exceeds 2% of any species). Final testing therefore reports both all **7,250 test photographs** and the **6,484 photographs from unseen photographers**.

All compared models resize RGB images to 224×224 squares (slight aspect-ratio distortion, identical across splits) and apply data augmentation during training only. Each run saves its best checkpoint by validation loss, while model choice uses **validation macro-F1** exclusively—the test set is touched **once**, after the final model is locked. Because each model runs once (seed 42), we treat gaps under **0.03** macro-F1 as potential noise and favour the cheaper model, backed by a 2,000-draw paired bootstrap (both by photograph and by photographer).
