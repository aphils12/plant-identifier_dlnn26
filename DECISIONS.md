# Decision log

One entry per decision, with its code from the [roadmap](https://claude.ai/artifact/GZKvb4BC4n3HCWbRpXnCjW) (D0.1, D1.5, …). It is the basis for the report and the oral defense: every member must be able to explain the reason behind each choice.

**Rule:** every decision and every assumption goes here, in the same session it is made, including small ones (a hyperparameter, a dropped experiment, a change of plan) and decisions that reverse an earlier one. Never delete an entry: if a decision changes, add a new entry or a dated line under the old one, so the history of *why* stays visible for the defense.

To add a decision, copy the template:

```markdown
### Dx.y Title
- **Decision:** what was chosen.
- **Alternatives:** what was left out, and why each was rejected.
- **Why:** the arguments, with numbers whenever possible.
- **Assumptions:** what we take as true without having checked it (or what would make us reopen the decision).
- **Source:** class and slide (e.g. CNNs_TF2 slide 111), assignment section, notebook or results file the argument comes from.
- **In the code:** file or notebook where the decision is applied.
- **Decided by:** who proposed it and who closed it.
- **Status:** closed on dd/mm, or open.
```

Older entries (before 02/12) may lack the Assumptions, Source or Decided by fields; fill them in when you touch the entry.

---

## Phase 0 · Kick-off and organization

### D0.1 Where the code lives
- **Decision:** GitHub + Google Colab.
- **Alternatives:** a shared Drive or OneDrive folder; Kaggle Notebooks.
- **Why:** the commit history shows each member's contribution, which matters because grades are individual. Colab opens notebooks directly from GitHub.
- **Status:** closed on 22/11.

### D0.2 Framework
- **Decision:** TensorFlow 2 / Keras.
- **Alternatives:** PyTorch.
- **Why:** it is the framework of the classes and labs (callbacks, CNN, Grad-CAM), so we reuse the course material.
- **Status:** closed on 22/11.

### D0.3 Where to train
- **Decision:** Google Colab (T4 GPU), with the data in a zip on the shared Drive.
- **Alternatives:** Kaggle Notebooks; personal computers.
- **Why:** free GPU. The images are copied from the zip to the Colab disk at the start of each session, because Drive is very slow at reading thousands of small files. Everyone uses the same runtime version (2026.10), so results are comparable.
- **In the code:** first cell of each notebook; `src/config.py`.
- **Status:** closed on 29/11.

### D0.4 Work rhythm
- **Decision:** a weekly 30-minute online meeting, plus chat.
- **Status:** closed on 22/11.

## Phase 1 · Scope, data and metrics

### D1.1 and D1.2 Task and problem
- **Decision:** image classification. Input: a photograph of a plant. Output: the species and the 5 most likely ones.
- **Alternatives:** time series, text, tabular regression.
- **Why:** a real problem (field identification by non-experts, biodiversity monitoring) that uses what was taught in class: CNNs, transfer learning and Grad-CAM.
- **In the code:** `report/01_task_definition.md`.
- **Status:** closed on 22/11.

### D1.3 and D1.6 Data source and dataset
- **Decision:** Pl@ntNet-300K v2 (Zenodo, record 10419064), raw.
- **Alternatives:** a preprocessed Kaggle dataset; Oxford 102 Flowers; our own iNaturalist or GBIF export.
- **Why:** a preprocessed dataset would force a comparison with existing solutions. Oxford Flowers is heavily studied and has results close to the ceiling. Pl@ntNet-300K has real user photographs, the official split, per-image metadata (organ, author, observation) and published results to compare with.
- **In the code:** `notebooks/00_download_data.ipynb` (downloads only the 20 species, from the 41.8 GB remote zip).
- **Status:** closed on 22/11 and 29/11.

### D1.5 Scope: how many species, and which
- **Decision:** 20 species in 10 pairs of the same genus.
- **Alternatives:** 30 to 50 species, keeping the imbalance (the option suggested in the roadmap); species from a specific context; all 1,000 species.
- **Why:**
  1. **Reliable evaluation:** each species needs at least 100 photographs in validation and in test, so the per-species F1 and the confusion matrix are reliable.
  2. **Enough training data:** each species needs close to 1,000 training photographs.
  3. **Resources:** it must fit in free Colab. The subset takes 4.7 GB, against 41.8 GB for the full dataset.
  4. **Error analysis:** same-genus pairs let us measure how many errors happen between look-alike species.
- **Reproducible rule:**
  1. Exclude the `spp.` classes, repeated names and the genera that have a `spp.` class.
  2. Count only flower, leaf, fruit, whole plant (habit) and bark photographs.
  3. Keep the species with at least 100 photographs in validation and in test. This leaves 71 species.
  4. Of these, only **10 genera have 2 or more species**. In each one, pick the 2 species with the most training photographs.

  The rule gives exactly the 20 species, with no hand-picking. We did not even need to fix the number 20: it is what the rule produces.

  The 100-photo minimum is what controls the number of pairs:

  | Minimum photos in validation and test | 50 | 75 | **100** | 150 | 200 |
  |---|---|---|---|---|---|
  | Pairs | 19 | 16 | **10** | 8 | 7 |

  A lower minimum gives more species, but the per-species F1 becomes less reliable. A higher minimum leaves too few species for the task.
- **In the code:** `src/data.py` (`select_species`). The full analysis is in `notebooks/01a_metadata_exploration.ipynb`, section 5. `python -m src.data` rebuilds `data/selection.csv` and confirms it matches the one in the repository.
- **Status:** closed on 29/11.

### Decisions linked to D1.5

| Topic | Decision | Why |
|---|---|---|
| Cleaning | Exclude the `spp.` classes, repeated names and the genera with a `spp.` class | *Lavandula spp.* and *Pelargonium spp.* overlap with the other species of those genera |
| Training | Up to 1,000 photographs per species (seed 42) | Nearly balanced training set (19,885 photos). Only *Cucurbita maxima* falls below (885) |
| Organs | Flower, leaf, fruit, whole plant and bark. Exclude `other`, `branch`, `scan` and `none` | The error analysis compares only flower with leaf: the test set has 4,643 flower and 2,350 leaf photographs, but only 144 fruit, 77 whole plant and 36 bark |
| Backgrounds (task 1.6) | Check with Grad-CAM, in phase 4, whether the network looks at the plant or at the background | In a sample of 100 training photos (5 per species), the background dominates in 33 and there are several plants in 13. The background dominates more in flower photos (39%) than in leaf photos (26%), and in the *Petrosedum* pair (7 of 10). Possible shortcuts: 7 of 10 *Tradescantia* in a pot or indoors, and the 3 *Cucurbita* fruits photographed indoors (`01_exploration`, `results/tables/background_check.csv`) |
| Evaluation | Full test set and a test set with new photographers only | 10.6% of the test photographs are from people who also have photographs of the same species in training (up to 23.4% for *Cucurbita maxima*) |

### Data leakage

Checked in `src/data.py` and in `notebooks/01a_metadata_exploration.ipynb` (section 6, "Data leakage").

| Check | Result |
|---|---|
| The same image in two splits | 0 |
| The same observation (the same plant, at the same moment) in two splits | 0. Each observation has a single image. |
| Statistics computed on all the data | None: pixels are only divided by 255. |
| Augmentation outside training | No: the `Random*` layers are only active during training. |
| Test set used during development | No. The background check also used only training photos. |
| Photos from someone who photographed the same species in training | 11.2% in validation and 10.6% in test. This is partial leakage: it may be the same plant or the same place on another day, with the same camera. |

- **Decision:** there is no strict leakage. For the partial leakage, the test set is evaluated on all photos and on new-photographer photos only, and the difference goes into the error analysis.
- **Validation:** it is used by the callbacks and to compare models, so its numbers only serve to choose the model (the "information leak" from the W3 class). The final result is the test result, measured once.
- **Species choice:** the rule uses the number of validation and test photos, but not their content nor any model's performance, so it is not leakage.

### D1.4 Main metric
- **Decision:** macro-F1, with top-1 and top-5 accuracy; inference time and parameter count as secondary metrics.
- **Why:** validation and test are not balanced (from 111 to 766 test photographs per species), and accuracy would be dominated by the species with the most photographs. Macro-F1 gives every species the same weight. Top-5 measures real usefulness, because apps show a list of likely species. **Common-sense baseline** (workflow from the W3 class): with 20 classes, guessing at random gives 5% accuracy and 25% top-5. Any model must be well above this to show it has learned.
- **In the code:** `notebooks/02_baseline_cnn.ipynb` computes macro-F1, accuracy, top-5, the confusion matrix and inference time, and records the parameter count.
- **Alternatives:** accuracy only (rejected: dominated by the largest species); macro-averaged per-species accuracy + top-5 (simpler to explain, but F1 also penalizes false positives).
- **Assumptions:** that the test set keeps its official imbalance (111 to 766 photos per species); that top-5 reflects how identification apps are really used.
- **Source:** assignment ("Evaluation measure(s)": accuracy, but memory or running time could also be considered); Class_3_MLfundamentals slide 35 (choose the metric; beat a common-sense baseline).
- **Decided by:** proposed in the roadmap and implemented by Ana Carapinha (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

## Phase 2 · Pipeline and baseline

The four decisions were closed in the roadmap review of 02/12, each with the option the code already applies.

### Alignment with the classes (CNN, slides 92 to 108)

The baseline follows the class's cats-vs-dogs example. The remaining differences are justified:

| Class | Project | Why |
|---|---|---|
| `ImageDataGenerator` and `fit_generator` | `tf.data` and `Random*` layers inside the model | `ImageDataGenerator` no longer exists in Keras 3. The slides themselves say to use `fit` instead of `fit_generator`. The layers apply the same transformations and are only active during training. |
| `shear_range=0.2` | No shear | In `ImageDataGenerator` the value is in degrees: 0.2° has no visible effect. |
| `Dense(1, sigmoid)` output and `binary_crossentropy` | `Dense(20, softmax)` and `sparse_categorical_crossentropy` | 20 classes instead of 2, and the labels are integers from 0 to 19. |
| 30 to 100 fixed epochs | Up to 100 epochs, with `EarlyStopping`, `ModelCheckpoint` and `ReduceLROnPlateau` | The callbacks from the W3 class: avoids training twice to find the number of epochs. |
| `train/validation/test` folders per class | The `data/selection.csv` list with each image's path | Lets us filter by organ and keep the official split without copying images. |

Everything else is the same as in class: 150 × 150, Conv 32-64-128-128 with MaxPooling, Flatten, Dropout(0.5), Dense(512), RMSprop with learning rate 1e-4, 40° rotation, shifts and zoom of 0.2, and horizontal flip.

### Validation results

| Model | Resolution | Parameters | Epochs | Accuracy | Macro-F1 | Top-5 | ms per image |
|---|---|---|---|---|---|---|---|
| `baseline_cnn`: 5 convolutions, no Dense(512), RMSprop 1e-3, light augmentation | 180 | 1.23 M | 33 | 0.713 | 0.662 | 0.947 | 0.39 |
| `class_cnn_noreg`: same as class, without augmentation or Dropout | 150 | 3.46 M | 20 (best: 10) | 0.548 | 0.486 | 0.884 | 0.39 |
| `class_cnn` with `ReduceLROnPlateau` (run of 30/11) | 150 | 3.46 M | 45 | 0.560 | 0.505 | 0.885 | 0.26 |
| `class_cnn`: same as class, fixed learning rate | 150 | 3.46 M | 58 | 0.634 | 0.579 | 0.912 | 0.29 |

For `baseline_cnn`, 32.6% of the errors are with the other species of the same genus, about 6 times what chance would give (1 in 19, i.e. 5.3%). The species with the worst F1 are *Cucurbita maxima* (0.32), *Calendula arvensis* (0.39), *Petrosedum rupestre* (0.40) and *Cucurbita pepo* (0.41). It gets 81% of flower photos right and 54% of leaf photos. The 1e-3 learning rate was high: validation oscillated during the first 15 epochs, and `ReduceLROnPlateau` lowered it five times.

Without augmentation or Dropout (`class_cnn_noreg`), the network overfits as in the class example: training accuracy reaches 95% while validation stays at 54%, and the validation loss starts rising again from epoch 10 (`results/figures/class_cnn_noreg_*.png`).

With augmentation and Dropout (`class_cnn`), the overfitting disappears: the training and validation curves stay together. But with `ReduceLROnPlateau`, the learning rate dropped from 1e-4 to 7.8e-7 and the network stopped at 56%, while still learning (`results/figures/class_cnn_reducelr_*.png`). As in class, the `class_cnn` runs now use a fixed learning rate of 1e-4 and `EarlyStopping` with a patience of 15, because with augmentation the network needs more epochs.

With the fixed learning rate, `class_cnn` reached 0.634 accuracy and 0.579 macro-F1, and the training and validation curves still stay together (63% and 62%): it does not overfit, but it is still learning when `EarlyStopping` stops it, because validation oscillates a lot. The three runs show the trade-off between overfitting and underfitting:

| Run | Regularization | Train / validation | Macro-F1 | Diagnosis |
|---|---|---|---|---|
| `class_cnn_noreg` | None | 95% / 54% | 0.486 | Overfitting |
| `class_cnn` | Strong (the class's) and learning rate 1e-4 | 63% / 63% | 0.579 | Underfitting: learns slowly |
| `baseline_cnn` | Light and learning rate 1e-3 | 78% / 71% | 0.662 | The best balance |

The class's regularization was designed for 2,000 images of cats and dogs. With 20,000 images there is less risk of overfitting, and lighter augmentation with a larger learning rate gives better results. `class_cnn_noreg` does not need to be rerun without `ReduceLROnPlateau`: the best epoch was 10, before the learning rate was reduced.

**Proposal:** `baseline_cnn` stays as the reference from-scratch CNN to compare with the pretrained models of phase 3.

### D2.1 Train / validation / test split
- **Decision:** official Pl@ntNet split, filtered to the 20 species.
- **Alternatives:** a new stratified 70/15/15 split (rejected: loses comparability with published results and adds leakage risk); k-fold (rejected: multiplies training time by k; the class presents it for small datasets).
- **In the code:** official split, filtered to the 20 species (the suggested option). Checked in `src/data.py`: no image and no observation (`PN_observation_id`) appears in two splits. The test set is used only once, at the end.
- **Assumptions:** each observation has one image (checked); the remaining risk is the same photographer in train and test, handled by the "new photographers only" test (see "Data leakage").
- **Source:** Class_3_MLfundamentals slides 5–7 (why validation and test are separate; tuning on validation leaks information), slide 16 (redundancy between splits), slides 10–14 (k-fold for little data).
- **Decided by:** proposed and checked by Ana Carapinha (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

### D2.2 Data augmentation
- **Decision:** light augmentation as Keras `Random*` layers, in training only (flip, small rotation, zoom 0.2) for the reference model; the class transformations are kept only for the `class_cnn` comparison runs.
- **Alternatives:** the class's strong augmentation for every model (rejected: `class_cnn` underfit, macro-F1 0.579 vs 0.662); no augmentation (rejected: `class_cnn_noreg` overfit, 95% train vs 54% validation); offline augmentation (rejected: disk use and leakage risk).
- **In the code:** the class transformations (40° rotation, shifts and zoom of 0.2, horizontal flip), as Keras layers, in training only. To show the effect, the same network is also trained without augmentation (`regularize = False`), as in class. `baseline_cnn` uses the lighter version.
- **Assumptions:** the class's strong augmentation was tuned for 2,000 cats-and-dogs images; with ~20,000 training photos there is less overfitting to fight.
- **Source:** CNNs_TF2 slides 102–106 (augmentation against overfitting; it only remixes existing information, so it is combined with Dropout); Class_3_MLfundamentals slide 22 (more data is the best remedy); "Validation results" above.
- **Decided by:** tested by Ana Carapinha (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

### D2.3 Baseline
- **Decision:** the class CNN (4 convolutional blocks, Dense(512)) as the class reference, plus a lighter variant; `baseline_cnn` (macro-F1 0.662 on validation) is the from-scratch reference that the pretrained models must beat.
- **Alternatives:** a small 2–3 block CNN (the roadmap's original suggestion); a classical model (rejected: needs hand-made features); only the published result (rejected: shows nothing of our pipeline).
- **In the code:** the class CNN, with 4 convolutional blocks and Dense(512). The roadmap suggested 2 to 3 blocks, but following the class network lets us compare with what was taught and justify each layer.
- **Assumptions:** that the validation set has not been overused for this choice (4 runs).
- **Source:** Class_3_MLfundamentals slide 35 (workflow: beat a baseline, build a model that overfits, then regularize); CNNs_TF2 slides 91–109 (the class network).
- **Decided by:** proposed by Ana Carapinha in the roadmap (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

### D2.4 Image resolution
- **Proposal:** 150 × 150 for from-scratch CNNs, as in class; 224 × 224 for pretrained models, the native input of VGG16 and the one used in the class's `GRAD_CAM.py`; for the final model, compare 150 with 224 to show the trade-off between accuracy and efficiency.
- **Decision:** the proposal above.
- **Alternatives:** 224 for everything (the roadmap's original suggestion); 128 for speed.
- **In the code:** 150 × 150 in `02_baseline_cnn`. `IMG_SIZE = 224` in `src/config.py` is kept for the pretrained models.
- **Assumptions:** that the 150 vs 224 comparison fits in the GPU time before 11/12; if not, it becomes one sentence in the report. Most source images are 675 × 900 (`01_exploration`).
- **Source:** CNNs_TF2 slides 91–97 (150 × 150 in the class example); CNNs_TF2 slide 117 and `GRAD_CAM.py` (VGG16 at 224 × 224).
- **Decided by:** proposed by Ana Carapinha in the roadmap (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

## Phase 3 · Modelling

### D3.5 Class imbalance
- **Decision:** no class weights or oversampling: the training set is already balanced by the 1,000-photo cap (885 to 1,000 per species, at most 1.13×). The imbalance that remains, in validation and test (111 to 766), is handled with macro-F1 (D1.4).
- **Alternatives:** class weights (the roadmap's original suggestion, written before the cap); oversampling (risk of memorizing rare photos); focal loss (one more hyperparameter).
- **Why:** with a balanced training set, weighting the loss would change almost nothing.
- **Assumptions:** the 1,000-photo cap stays; if it changes, this decision reopens. Roadmap task 3.7 becomes optional.
- **Source:** D1.5 (cap) and D1.4 (macro-F1); `data/README.md` (counts per species).
- **Decided by:** proposed by Ana Carapinha in the roadmap (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

### D3.2 Pretrained model
- **Proposal:** VGG16 (the class network) and MobileNetV2 (light), compared: heavy vs light gives the accuracy vs efficiency trade-off the assignment asks for.
- **Alternatives:** MobileNetV2 or EfficientNetB0 only (not taught in class); ResNet50 (the class calls ResNet "the default choice in practice", CNNs_TF2 slide 80; used in the Pl@ntNet-300K paper).
- **Assumptions:** there is GPU time for two models before 7/12; if not, VGG16 stays, because the phase 4 Grad-CAM uses it.
- **Source:** CNNs_TF2 slides 110–113 (feature extraction, then fine-tuning) and 117; `GRAD_CAM.py` (VGG16, `block5_conv3`).
- **Decided by:** proposed by Ana Carapinha in the roadmap (30/11).
- **Status:** open.

## Roadmap review of 02/12

Changes made to the roadmap after checking it against the assignment, the class slides and the repo (details in each roadmap item's "Revisão 02/12" box):
- Defense date corrected to 4 January 2027, 18:00, Teams (it said February).
- Closed: D1.4, D2.1, D2.2, D2.3, D2.4, D3.5 and D5.3 (report language, already decided on 30/11). Tasks 1.1, 2.3, 2.4, 2.5 and 2.6 ticked.
- New tasks: 2.7 (fix the shared code: `make_datasets` missing in `src/data.py`, two callback helpers, `DRIVE_DIR` overwritten at the end of `src/config.py`) and 4.7 (test on the full test set and on new photographers only).
- D3.2: VGG16 no longer marked as not recommended. D4.1: "performance by number of photos" kept, but counting validation and test photos (training is balanced).
- **Requested by:** Ana, on 02/12.


## Phase 5 · Report and submission

### D5.3 Report language
- **Decision:** English.
- **Why:** the assignment and the classes are in English, and one of the grading criteria is *"quality of the report and language adequacy"*. The notebooks and the code are already in English.
- **Assignment rules:** at most 5 pages (Arial 11). Annexes are **not considered**, so everything that counts must fit in the 5 pages. There is no need to explain what a CNN is. A single zip with the group number (for example, `GROUP 4.zip`).

### Submission and defense (checked on Moodle on 30/11)
- **Submission:** on Turnitin, activity **"Second Epoch Exam - Deliverables"** (General section). It closes on **19/12/2026 at 00:00**, i.e. at the end of 18/12. The zip contains the **report as a PDF**, the source code and the dataset link.
- **Two Turnitin activities:** there is also a "Second Epoch - Project" in the week of 14 to 20/12, which seems to be left over from the previous year (it starts in 2025). The one in the General section looks like the current one. The group decided to confirm close to the deadline (around 15/12), because the professor may still revise the activities. To be safe, the zip contains the PDF report, the code and the dataset link, which satisfies both.
- **Oral defense:** **4 January 2027, from 18:00, on Microsoft Teams** (announcement of 25/11). Each group's time slot will be published by the end of December. There is no information on the duration or format.
- **Groups:** final since 9/11 (`EDSA_Groups_DLNN.xlsx`), no changes possible.
- Moodle says nothing about the language, pages or annexes: those rules come only from the assignment.
- **In the report:** `report/01_task_definition.md` (draft of 1.1, in English).
- **Status:** closed on 30/11.
---

## Defense questions: where each justification is

Preparation for the oral defense: each likely question and where its answer is justified. `01a` is `notebooks/01a_metadata_exploration.ipynb`, and "Conclusions" are the conclusion cells of each section.

| # | Question | Short answer | Where |
|---|---|---|---|
| 1 | Why the official split, and not 70/15/15? | It allows comparison with published results and already avoids leakage between observations. With 10%, each species has ≥ 111 test photos. | `01a`, section 1 |
| 2 | What is the long tail? | The 20% of species with the most photos have 89.3% of the photos; the median is 28. | `01a`, section 2 |
| 3 | Don't 20 species make the problem easy? | The 1,000 don't fit (41.8 GB, many with < 100 photos). The same-genus pairs make it hard: 32.6% of errors are with the sister species. | `01a`, sections 2 and 5; D1.5; phase 2 results |
| 4 | Why keep bark, with so few photos? | The criterion is being a real part of the plant, not the number of photos. | `01a`, section 3 |
| 5 | What is an observation? | One plant photographed by someone at one moment. None appears in two splits. | `01a`, sections 1 and 6 (Data leakage) |
| 6 | Why exclude the `spp.` classes? | They are only a genus and overlap with the true species. | `01a`, section 4.1 |
| 7 | Why exclude repeated names? | Same name, different classes: errors between them would not be real. | `01a`, section 4.1 |
| 8 | Why is the same photographer a problem? | Same plant, place or camera: the test becomes optimistic. It is 10.6% of our test set. | `01a`, sections 4.2 and 6; "Data leakage" |
| 9 | Are there dominant photographers? | In the full dataset, in 95 species; in our 20, none (maximum of 2%). | `01a`, sections 4.3 and 6 |
| 10 | Do the licenses have implications? | Academic use is allowed; citing the dataset is mandatory. | `01a`, section 4.4 |
| 11 | How did you get to the 20 species? | A 4-step rule, with no hand-picking; it reproduces `selection.csv`. | `01a`, section 5; `src/data.py`; D1.5 |
| 12 | Why a minimum of 100 photos? | 50 → 19 pairs but unreliable F1; 200 → 7 pairs. | `01a`, section 5; D1.5 |
| 13 | Why same-genus pairs? | They measure errors between look-alike species: 32.6% against 5.3% by chance. | `01a`, section 5; phase 2 results |
| 14 | Does the 1,000-photo cap throw data away? | Yes, on purpose: without it, 6,117 against 885 photos; with it, 1.13 times. | `01a`, section 6 |
| 15 | Why macro-F1 and not accuracy? | The test set has 111 to 766 photos per species; macro-F1 gives them all the same weight. | `01a`, section 6; D1.4 |
| 16 | What is the organ shortcut? | *T. zebrina* has 95% leaf photos; the network gets 81% right on flowers and 54% on leaves. | `01a`, section 6; phase 2 results |
| 17 | Is there leakage? | Not strict; there is the partial same-photographer leak, handled in the test. | `01a`, Data leakage; "Data leakage" |
| 18 | Why don't you report the validation score? | Validation was used to choose the model; the final result is the test result. | `01a`, Data leakage; "Data leakage" |
| 19 | Does the species rule look at the test set? | Only at the number of photos, not at the content nor at results. | `01a`, section 5; "Data leakage" |
| 20 | What is the common-sense baseline? | 5% accuracy and 25% top-5 at random; the from-scratch CNN reaches 71% and 95%. | D1.4; `02_baseline_cnn`, "Results on validation" |
| 21 | What do the metadata not show? | The image content: the background dominates in 33 of 100 photos. | `01a`, Summary; `01_exploration`; "Backgrounds" |
| 22 | The main message of the exploration? | Long tail and overlapping labels → objective rule, 20 species in pairs, balanced training, test without strict leakage, macro-F1. | `01a`, Summary |
| 23 | Doesn't reducing to 150 px throw detail away? | Yes, for speed, as in class; the 150 vs. 224 comparison measures how much it costs. | `01_exploration`, Image sizes; D2.4 |
| 24 | Doesn't making 3:4 photos square distort them? | Slightly, but in the same way in every split; cropping could cut off the plant. | `01_exploration`, Image sizes |
| 25 | What about wrong organ labels? | The model does not use the organ; it only enters the flower vs. leaf comparison, with thousands of photos. | `01_exploration`, Some examples |
| 26 | Aren't 100 photos by eye few and subjective? | It is a sample to detect risks, with criteria fixed beforehand; Grad-CAM confirms. | `01_exploration`, Backgrounds |
| 27 | Why only training photos in the background check? | The test set is looked at only once, at the end, so no decision depends on it. | `01_exploration`, Backgrounds |
| 28 | Why are the rare species the hardest? | Not because of training (balanced); hypotheses: more varied, look-alike pairs, mixed organs, less stable F1. | `01_exploration`, Summary |
| 29 | *C. maxima* has more photos from the same photographer and is the worst. A contradiction? | No: it is one influence among several; the new-photographers test will show. | `01_exploration`, Summary |
| 30 | How would you prove the pot shortcut? | Grad-CAM on the *Tradescantia* and accuracy with and without a pot. | `01_exploration`, Backgrounds; phase 4 |
