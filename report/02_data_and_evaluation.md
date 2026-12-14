# 2. Data and evaluation

## Dataset

We use Pl@ntNet-300K-v2 (Garcin et al., 2026; <https://doi.org/10.5281/zenodo.10419064>, CC BY 4.0), the second version of the dataset introduced by Garcin et al. (2021). It contains 306,087 field photographs of 1,000 species, taken by users of the Pl@ntNet app, with an official train, validation and test split. Most species have very few photographs: the median is 28.

## Selecting the species

We chose the species with a fixed rule, without picking them by hand. We removed the `spp.` classes and the genera that have one, because they overlap with named species. We kept photographs of flowers, leaves, fruit, bark and whole plants. We then required at least 100 photographs per species in both the validation and the test sets, so that per-species F1 rests on enough images. Of the 71 species that pass, only ten genera have two or more. In each, we took the two species with the most training photographs. This gives 20 species in ten same-genus pairs, so we can measure how often the model confuses a species with its closest relative. The minimum sets the size of the task: 50 photographs would give 19 pairs, and 200 only seven.

We capped training at 1,000 photographs per species (random sample, seed 42). The training set is therefore almost balanced (885 to 1,000 per species), and no class weighting is needed. The evaluation sets keep their natural imbalance, from 111 to 766 test photographs per species. The subset has 19,885 training, 7,243 validation and 7,250 test photographs (4.7 GB), small enough for Google Colab.

Two features of the data shape the error analysis. Flowers make up 64% of the test photographs and leaves 32%, with too few fruit, bark and whole-plant photographs to analyse separately. In a sample of 100 training photographs, the background filled more than half the frame in 33, and 13 showed several plants.

## Leakage

We kept the official split. No image and no observation appears in more than one split, and no statistic is computed on validation or test data (pixels are only divided by 255). One partial leak remains: 10.6% of the test photographs come from a photographer who also contributed training photographs of the same species, possibly of the same plant or place. We therefore report the test results twice: on all 7,250 photographs, and on the 6,484 from new photographers.

## Evaluation measures

Our main measure is **macro-F1**, which gives every species the same weight, whereas accuracy would favour the species with the most photographs. We also report top-1 and top-5 accuracy, since identification apps show a short list of candidates. Random guessing gives 5% and 25%. To weigh accuracy against cost, we report each model's parameters, file size and time per image on the same GPU.

All choices between models use the validation set only (each run checkpoints by validation loss; candidate choice uses validation macro-F1). All compared models resize RGB images to 224×224 squares and apply data augmentation during training only. Differences below 0.03 macro-F1 count as noise (repeating a run moved the score by up to 0.025) and favour the cheaper model, backed by a 2,000-draw paired bootstrap by photograph and by photographer. The test set is evaluated once, with the final model, by a function that refuses a second run.
