# Decision log

One entry per decision, with its code from the [roadmap](https://claude.ai/artifact/GZKvb4BC4n3HCWbRpXnCjW) (D0.1, D1.5, …). It is the basis for the report and the oral defense: every member must be able to explain the reason behind each choice.

**Rule:** every decision and every assumption goes here, in the same session it is made, including small ones (a hyperparameter, a dropped experiment, a change of plan) and decisions that reverse an earlier one. Never delete an entry: if a decision changes, add a new entry or a dated line under the old one, so the history of *why* stays visible for the defense.

**This is the only place for decisions** (since 02/12, requested by R2). `README.md` only has context: goal, team, index, dataset, species, repository structure and work environment. The decision table it had (22/11) was removed; its content is in D1.3, D1.4, D1.5 (and "Decisions linked to D1.5") and D2.1.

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
- **05/12 addendum (when to use a branch):**
  - *Decision:* code (`src/`, `requirements*.txt`, the code cells of shared notebooks) goes through a short branch and a PR, merged **the same day** if possible, and the branch is deleted right after the merge. Outputs only (re-running a notebook without changing its code) and documentation (`DECISIONS.md`, `README.md`, `data/README.md`) may be committed directly to `main`.
  - *Alternatives:* (a) every change through a PR (the working rule until today), rejected because branches piled up and, for outputs and documentation, the review protects nothing; (b) everything directly on `main`, rejected because Colab clones `main` (the first cell of every notebook), so a bug in `src/` would reach every member's session at once, unseen.
  - *Why:* from 02/12 to 05/12, `chore/translate-to-english` stayed 8 commits ahead of `main` without a PR. The notebooks on Colab cloned the old `main`, so `01_exploration` (`from src import plots`) and, potentially, 3.1 and 3.2 (`make_datasets`, `make_callbacks`) failed. The trouble came from a long-lived branch, not from branches as such. Merged as PR #3 on 05/12.
  - *Assumptions:* commits directly on `main` still show who did what (the author is in each commit), so D0.1's reason holds; a PR additionally records who approved the change, useful in the defense; members pull before committing to `main`, to avoid conflicts in notebook outputs.
  - *Housekeeping:* delete merged branches (GitHub "Delete branch" button on the PR; locally `git branch -d <branch>` and `git fetch --prune`), or turn on Settings > General > "Automatically delete head branches".
  - *Source:* this session's Colab errors (05/12); the PR-for-everything rule was a working convention, never a group decision.
  - *Decided by:* proposed by R? on 05/12 (with Claude); to confirm with the group.
  - *Status:* open (proposal, 05/12).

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
- **03/12 addendum (exploration runs locally too):** training and test stay on Colab (T4). The notebooks that need no GPU may also run on a personal computer: `01_exploration` now detects Colab vs. local and takes its paths from `src/config.py` (local: `plantnet20_v1.zip` copied by hand to `data/raw/`, unzipped to `data/raw/plantnet20/`; `selection.csv` falls back to the committed `data/selection.csv`). `01a_metadata_exploration` already had a local branch (metadata CSVs in `data/raw/`). `00_download_data` stays Colab-only: it streams from the 41.8 GB Zenodo zip into Drive and was run once. *Alternatives:* moving 00/01/01a to an archive folder, or deleting them, were rejected because they are the evidence for D1.5 and "Backgrounds" in the defense. *Assumptions:* local runs read the same zip and `selection.csv` as Colab, so the figures do not change; `background_check.csv` written locally goes to `data/raw/` (not in git), and the official copy stays the one on Drive / `results/tables`. *Bug fixed with it:* `src/config.py` crashed on import (`ModuleNotFoundError: google`) on a Python without any `google` package, because `find_spec("google.colab")` raises instead of returning `None`; `IN_COLAB` is now computed inside a `try`. Colab behaviour is unchanged. *Source:* scan of the notebooks' code for `google.colab`, `/content` and `.fit(` (03/12). *Decided by:* R? (proposed with Claude, 03/12); to confirm with the group.
- **05/12 addendum (which code Colab runs):** on Colab, `01_exploration` imports `src/` from the GitHub clone in `/content`, not from the PC; the clone was only made once and never updated, and `main` did not yet have the 02/12–05/12 commits, so `from src import plots` failed. The first cell now fetches and pulls on every run, with a `BRANCH` variable (default `main`) to test a pushed branch before its PR is merged. *Assumption:* after a pull that changes `src/`, the kernel is restarted (Python keeps already-imported modules).

### D0.4 Work rhythm
- **Decision:** a weekly 30-minute online meeting, plus chat.
- **Status:** closed on 22/11.

### D0.5 Methods stay inside the class material (proposal, 07/12)
- **Proposal:** use only models and techniques taught in class, unless there is no class alternative; every exception is named and justified here. In practice:
  - **Pretrained model: VGG16 only.** It is the class network (CNN sl. 117) and the one `GRAD_CAM.py` uses. **Drop MobileNetV2** (not covered in class; D3.2). The accuracy vs efficiency trade-off is still shown, by own CNN (1.2 M parameters) vs VGG16 (21 M), frozen and fine-tuned.
  - **Keep the class head on VGG16** (Flatten → Dense(256) → Dropout(0.5)); do not switch to global average pooling (not in the class material read).
  - **float32, no mixed precision** (not covered; D3.7 ★ already says so).
  - **No unknown-species extension** (open-set detection is not class material; it was optional, conditional on ~11/12, and no pretrained model was ready by then).
  - **Hyperparameter tuning (task 3.4, D3.3): at most the learning rate**, the one setting the W6 class discusses; no KerasTuner.
  - Already in the code and taught: Conv2D + MaxPooling, Dropout, L2, data augmentation, RMSprop, EarlyStopping / ModelCheckpoint / ReduceLROnPlateau / CSVLogger, feature extraction then fine-tuning, Grad-CAM.
  - In the code but **not taught**, kept because they are simple and explainable in one sentence: macro-F1 and top-5 accuracy (D1.4; metrics, not methods), `BackupAndRestore` (only resumes after a Colab disconnect; changes no result when nothing breaks, D3.14), the "new photographers" test subset (D1.5).
- **Alternatives:** keep MobileNetV2 (a lighter model for the trade-off; but it needs batch normalization and depthwise convolutions explained, both outside the class); add ResNet50 (named in class as "the default choice in practice", CNN sl. 80, but never used in a lab: same explanation problem, and another ~1 h of T4).
- **Why:** the assignment grades "using ML concepts in the correct way" and the defense checks that every member can explain each choice (Syllabus, "Assessment"). This is the group's first deep learning course: a method nobody can explain costs more in the defense than the few F1 points it might add. The 3.2 result also shows that a bigger pretrained network is not automatically better here (D3.9, 07/12 result).
- **Assumptions:** the class material read is the slides, the Week 4 and Week 6 notes and the Grad-CAM script (the Week 5 notes and the solved labs were not read): if one of them covers a method listed above as "not taught", it moves to the taught list.
- **Source:** assignment, "Grading"; Syllabus, "Assessment"; the class material listed in the assumption above; group request of 07/12 ("keep it simple, inside the things we saw in class").
- **In the code:** nothing changed yet. If accepted: `3.5_efficiency_r4.ipynb` drops the `3.2_fe_mobilenetv2_r2` candidate (it skips missing models anyway); `src/models.py` can keep the MobileNetV2 option unused; `training_template.ipynb` (R4) should move to RMSprop and float32.
- **Decided by:** proposed by R? (07/12); to vote in the next meeting.
- **Status:** open (proposal, 07/12).
- **Also affected:** the roadmap text of task 3.1 still lists "batch normalization"; D3.8 already left it out. The meeting briefing with context and options for this and every other open decision is in the group folder (`Reuniao_ponto_de_situacao_e_decisoes.html`, 07/12).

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
| Extension | Unknown-species detection: optional, only at the end and only if the base model is ready by ~11/12 | Not recorded on 22/11; presumably so it does not delay the required work [Inferred]. Decided on 22/11; moved here from `README.md` on 02/12 |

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
- **Decided by:** proposed in the roadmap and implemented by R1 (30/11); closed in the roadmap review of 02/12.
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

With the fixed learning rate, `class_cnn` reached 0.634 accuracy and 0.579 macro-F1, and the training and validation curves still stay together (63% and 63% at the last epoch: 0.635 and 0.627; corrected from "62%" in the R1 review of 02/12): it does not overfit, but it is still learning when `EarlyStopping` stops it, because validation oscillates a lot. The three runs show the trade-off between overfitting and underfitting:

| Run | Regularization | Train / validation | Macro-F1 | Diagnosis |
|---|---|---|---|---|
| `class_cnn_noreg` | None | 95% / 54% | 0.486 | Overfitting |
| `class_cnn` | Strong (the class's) and learning rate 1e-4 | 63% / 63% | 0.579 | Underfitting: learns slowly |
| `baseline_cnn` | Light and learning rate 1e-3 | 78% / 71% | 0.662 | The best balance |

For `class_cnn` (fixed learning rate), 26.0% of the errors are with the sister species (690 of 2,650; `02_baseline_cnn`, cell "How many errors are with the other species of the same genus?"), against 32.6% for `baseline_cnn`.

- **06/12 addendum (re-run of `class_cnn`, 05/12):** `class_cnn` (fixed learning rate) was run again on 05/12 with the same code, seed 42 and settings (row 5 of `experiments.csv`, logged at 23:08). It stopped at **84 epochs** instead of 58 and reached accuracy **0.651**, macro-F1 **0.604**, top-5 0.933, 0.28 ms per image. Sister-species errors: 30.2% (763 of 2,530). Flowers 0.730, leaves 0.515. The saved outputs of `02_baseline_cnn.ipynb` now show this run. The 30/11 numbers in the table above stay valid as that run's record (row 4 of `experiments.csv`). `results/figures/class_cnn_*` were not regenerated in this commit, so they still show the 30/11 run.
  - *What it means:* same code and seed, +0.025 macro-F1. The likely cause is GPU non-determinism: small numeric differences change the trajectory, so `EarlyStopping` fired 26 epochs later [Inferred: not tested]. It supports the 30/11 diagnosis (the class CNN underfits and was still learning when stopped), and it is a first warning that one run per configuration has noise of a few F1 points (see A7 and D3.8).
  - *Which number the report uses:* to decide (R3/R5). Proposal: keep the 30/11 run as the phase 2 record, and cite the 05/12 run only as evidence of run-to-run variation. Do not pick the better one because it is better.
  - *Source:* `02_baseline_cnn.ipynb` outputs (cells 8, 12, 14, 15, 17), 05/12.
  - *Recorded by:* R? (with Claude), 06/12.

The class's regularization was designed for 2,000 images of cats and dogs. With 20,000 images there is less risk of overfitting, and lighter augmentation with a larger learning rate gives better results. `class_cnn_noreg` does not need to be rerun without `ReduceLROnPlateau`: the best epoch was 10, before the learning rate was reduced.

**Proposal:** `baseline_cnn` stays as the reference from-scratch CNN to compare with the pretrained models of phase 3.

### D2.1 Train / validation / test split
- **Decision:** official Pl@ntNet split, filtered to the 20 species.
- **Alternatives:** a new stratified 70/15/15 split (rejected: loses comparability with published results and adds leakage risk); k-fold (rejected: multiplies training time by k; the class presents it for small datasets).
- **In the code:** official split, filtered to the 20 species (the suggested option). Checked in `src/data.py`: no image and no observation (`PN_observation_id`) appears in two splits. The test set is used only once, at the end.
- **Assumptions:** each observation has one image (checked); the remaining risk is the same photographer in train and test, handled by the "new photographers only" test (see "Data leakage").
- **Source:** Class_3_MLfundamentals slides 5–7 (why validation and test are separate; tuning on validation leaks information), slide 16 (redundancy between splits), slides 10–14 (k-fold for little data).
- **Decided by:** proposed and checked by R1 (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

### D2.2 Data augmentation
- **Decision:** light augmentation as Keras `Random*` layers, in training only (flip, small rotation, zoom 0.2) for the reference model; the class transformations are kept only for the `class_cnn` comparison runs.
- **Alternatives:** the class's strong augmentation for every model (rejected: `class_cnn` underfit, macro-F1 0.579 vs 0.662); no augmentation (rejected: `class_cnn_noreg` overfit, 95% train vs 54% validation); offline augmentation (rejected: disk use and leakage risk).
- **In the code:** both versions are Keras `Random*` layers, active in training only, in `src/models.py`: `light_augmentation()` (flip, rotation 0.1, zoom 0.2), used by `baseline_cnn` and by every phase 3 model, and `class_augmentation()` (40° rotation, shifts and zoom of 0.2, flip), used only by the `class_cnn` comparison runs in `02_baseline_cnn.ipynb` (where `regularize = False` trains the same network without augmentation, as in class). *(Corrected in the R1 review of 02/12: this line used to describe only the class version.)*
- **Assumptions:** the class's strong augmentation was tuned for 2,000 cats-and-dogs images; with ~20,000 training photos there is less overfitting to fight.
- **Source:** CNNs_TF2 slides 102–106 (augmentation against overfitting; it only remixes existing information, so it is combined with Dropout); Class_3_MLfundamentals slide 22 (more data is the best remedy); "Validation results" above.
- **Decided by:** tested by R1 (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.
- **12/12 wording correction (decision unchanged):** "rotation 0.1" is not a small rotation. Keras `RandomRotation` takes a fraction of a full turn, so 0.1 = up to **±36°**, close to the class's ±40° (checked in the Keras source). Zoom (0.2) and flip are also the same in both. The real difference between "light" and "class" augmentation is that the class version **shifts the image up to 20%** sideways and up/down, and fills the empty corners with the nearest edge pixels instead of a reflection. So the phase 2 finding reads: *adding 20% shifts made `class_cnn` underfit*, not "a larger rotation did". The report and the defense should describe it that way. Source: `src/models.py` (`light_augmentation`, `class_augmentation`, docstrings updated 12/12).

### D2.3 Baseline
- **Decision:** the class CNN (4 convolutional blocks, Dense(512)) as the class reference, plus a lighter variant; `baseline_cnn` (macro-F1 0.662 on validation) is the from-scratch reference that the pretrained models must beat.
- **Alternatives:** a small 2–3 block CNN (the roadmap's original suggestion); a classical model (rejected: needs hand-made features); only the published result (rejected: shows nothing of our pipeline).
- **In the code:** `src/models.py`: `build_baseline_cnn()` is the reference (5 convolutions 32-64-128-256-256, Flatten, Dropout 0.5, no Dense(512), light augmentation, RMSprop 1e-3, 180 px), restored exactly from commit `be29902`; `build_class_cnn()` is the class network (4 blocks, Dense(512), RMSprop 1e-4, 150 px), kept for the overfitting/underfitting comparison. `02_baseline_cnn.ipynb` now contains only the class runs. *(Corrected in the R1 review of 02/12: this line used to describe only the class CNN, and the reference's code existed only in git history.)*
- **Assumptions:** that the validation set has not been overused for this choice (4 runs).
- **Source:** Class_3_MLfundamentals slide 35 (workflow: beat a baseline, build a model that overfits, then regularize); CNNs_TF2 slides 91–109 (the class network).
- **Decided by:** proposed by R1 in the roadmap (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

### D2.4 Image resolution
- **Proposal:** 150 × 150 for from-scratch CNNs, as in class; 224 × 224 for pretrained models, the native input of VGG16 and the one used in the class's `GRAD_CAM.py`; for the final model, compare 150 with 224 to show the trade-off between accuracy and efficiency.
- **Decision:** the proposal above.
- **Alternatives:** 224 for everything (the roadmap's original suggestion); 128 for speed.
- **In the code:** 150 × 150 in `02_baseline_cnn`. `IMG_SIZE = 224` in `src/config.py` is kept for the pretrained models.
- **Assumptions:** that the 150 vs 224 comparison fits in the GPU time before 11/12; if not, it becomes one sentence in the report. Most source images are 675 × 900 (`01_exploration`).
- **Source:** CNNs_TF2 slides 91–97 (150 × 150 in the class example); CNNs_TF2 slide 117 and `GRAD_CAM.py` (VGG16 at 224 × 224).
- **Decided by:** proposed by R1 in the roadmap (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.
- **02/12 (R1 review):** `baseline_cnn`, the reference, was trained at **180 px**, which matches neither the 150 nor the 224 of this decision. How to compare it with the 224 px pretrained models is decision **D3.6**, on the roadmap for a vote.

### D2.5 One shared image pipeline in `src/` (roadmap task 2.7)
- **Decision:** the `tf.data` pipeline lives in `src/data.py` (`make_datasets`), and every notebook from phase 3 on uses it. It is the pipeline of `02_baseline_cnn.ipynb`, moved without changes: decode JPEG, resize to a square (bilinear), round to `uint8`, cache, shuffle (train only, seed 42), batch 32, prefetch. Images leave it as `uint8` 0-255 and each model scales them itself (`Rescaling(1/255)` from scratch; the base's `preprocess_input` for pretrained models).
- **Safety rule in the code:** `make_datasets` refuses the `test` split unless `allow_test=True`, which only task 3.6 (final evaluation) may pass.
- **Alternatives:** each notebook keeps its own copy of the loading code (rejected: versions drift, and differences in results could come from the pipeline instead of the model); `image_dataset_from_directory` (rejected in D2.1/"Alignment": it needs one folder per class and cannot filter by organ).
- **Why:** `training_template.ipynb` imported a `make_datasets` that did not exist, so every phase 3 notebook failed at the data cell. One pipeline also makes the rule "compare runs only under the same data and preprocessing" checkable.
- **Assumptions:** the moved pipeline is identical to the notebook's, so re-running `baseline_cnn` through it (3.1, `VARIANT = "reference"`) should land within run-to-run noise of 0.662. If it does not, the pipeline is the first suspect.
- **Source:** R1 review of 02/12 ("Review of R1" below); roadmap task 2.7; `02_baseline_cnn.ipynb` (cell "load_image / make_dataset").
- **In the code:** `src/data.py` (`load_selection`, `class_names`, `make_datasets`); `data/README.md`, "How to use it".
- **Decided by:** R2, in the R1 review (02/12). Task 2.7 belongs to R4: to confirm on Colab.
- **Status:** applied on 02/12; to confirm on the first Colab run.
- **06/12 update: confirmed.** The first Colab run through `make_datasets` (task 3.1, `VARIANT = "reference"`, 06/12, T4) reproduced `baseline_cnn`: macro-F1 **0.662** (same as the reference), accuracy 0.716 (0.713), top-5 0.945 (0.947), sister-species errors 32.1% (32.6%), 34 epochs (33). The moved pipeline is equivalent to the notebook's. R4 can tick task 2.7 in the roadmap. *Source:* `notebooks/3.1_own_model_r2.ipynb` outputs; `experiments.csv` row 6.

### D2.6 One callback helper
- **Decision:** every new run uses `src.train.make_callbacks(run_name)`: `BackupAndRestore`, `ModelCheckpoint` (best by `val_loss`), `CSVLogger`, `EarlyStopping` (patience 10, `restore_best_weights`) and `ReduceLROnPlateau` (factor 0.5, patience 3). These defaults are the ones `baseline_cnn` was trained with, so a phase 3 run that changes one thing compares cleanly with it. `src.callbacks.get_callbacks` stays, marked legacy, only so the four phase 2 runs remain reproducible.
- **Alternatives:** delete `get_callbacks` (rejected: `02_baseline_cnn.ipynb` imports it); keep both as equals (rejected: they had different defaults, patience 5 vs 10 and `ReduceLROnPlateau` patience 2 vs 3, so two runs could differ only because of the helper).
- **Why:** `BackupAndRestore` and `CSVLogger` matter on Colab (sessions drop) and do not change the training itself.
- **Assumptions:** none beyond the above.
- **Source:** Callbacks.pptx slides 3-8; R1 review of 02/12 ("Review of R1" below).
- **In the code:** `src/train.py`; `src/callbacks.py` (legacy).
- **Decided by:** R2, in the R1 review (02/12).
- **Status:** applied on 02/12.
- **12/12 fix (no change to training):** `ReduceLROnPlateau` now comes before `CSVLogger` in `make_callbacks`. It writes the current learning rate into each epoch's logs, and `CSVLogger` only records what is already there, so until now no log had a learning-rate column (the `lr1e3` schedule in D3.15 had to be reconstructed from the validation losses). From the next run on, logs of runs with `reduce_lr=True` get a `learning_rate` column. Callbacks run in list order and none of the others reads the rate, so results are unaffected. **Caveat:** resuming a run that was started before this change appends rows with one more column than the file's header; start such a run under a new `RUN_NAME` instead. Source: Keras source (`ReduceLROnPlateau.on_epoch_end`, `CSVLogger.on_epoch_end`).

## Phase 3 · Modelling

Phase 3 compares models, so it needs one comparison protocol (D3.7) and one reference (D3.6). Both affect every member's runs and are **on the roadmap for a vote**, with their context. Tasks 3.1 and 3.2 (R2) have code ready and are **not run yet**: no phase 3 numbers exist.

- **07/12 update:** two phase 3 runs exist now: 3.1 `reference` (macro-F1 0.662, D3.8) and 3.2 VGG16 feature extraction (macro-F1 0.636, D3.9). A review of every notebook output up to 3.2 is in the group folder (`Leitura_dos_resultados_ate_3.2.html`). Two process findings are recorded below as D3.14.

### D3.1 Modelling approach
- **Proposal:** own model + transfer learning, compared (the roadmap's ★ option): `baseline_cnn` with the class's regularizers (3.1), then a frozen pretrained base (3.2), then fine-tuning (3.3, R3).
- **Alternatives:** transfer learning only (less to discuss in the report); own model only (lower performance expected).
- **Why:** the assignment asks to discuss appropriate algorithms and the accuracy vs efficiency trade-off; a from-scratch vs pretrained comparison answers both. It also follows the class order: beat a baseline, overfit, regularize, then reuse a pretrained network (MLF sl. 35; CNN sl. 110-113).
- **Assumptions:** there is GPU time for 3 runs of 3.1 and 1-2 runs of 3.2 before 07/12.
- **Source:** assignment, "Approach"; MLF sl. 35; CNN sl. 110-113.
- **In the code:** `notebooks/3.1_own_model_r2.ipynb`, `notebooks/3.2_feature_extraction_r2.ipynb`.
- **Decided by:** proposed in the roadmap; supported by R1's comment (30/11).
- **Status:** open (roadmap vote).

### D3.6 Reference from-scratch CNN and its resolution (on the roadmap for a vote)
- **Context:** the pretrained models will run at 224 px (D2.4). The reference they must beat, `baseline_cnn`, was trained at 180 px. Comparing a 180 px scratch CNN with a 224 px VGG16 mixes two changes (model and resolution), which breaks the "one change at a time" rule; the report would not be able to say how much of the gain is transfer learning.
- **Options:**
  1. ★ **Retrain `baseline_cnn` at 224 px** once (`build_baseline_cnn(img_size=224)`), and use that run as the reference for 3.2/3.3. One extra run; 224 px has ~1.55× the pixels of 180 px, so it should take longer than the 15.4 min of the 180 px run (estimate, not measured).
  2. Keep `baseline_cnn` at 180 px as the reference and state the resolution difference in the report. No extra run, but a weaker comparison.
  3. Retrain at 150 px, as D2.4 literally says for scratch CNNs. Matches the class, but still differs from 224.
- **Assumptions:** the 3.1 runs stay at 180 px (they compare with the 180 px reference, so they are clean either way).
- **06/12 note (how to run option 1):** no notebook has this run yet. The smallest change is in R2's `3.1_own_model_r2.ipynb`: add `"reference_224": 0.0` to `VARIANTS` and set `IMG_SIZE = 224 if VARIANT == "reference_224" else 180`. `RUN_NAME` then becomes `3.1_own_cnn_reference_224_r2`. Not edited, because it is R2's notebook (one notebook per person, README). Estimated cost: ~25 min of T4 (1.55× the 15.4 min of the 180 px run; estimate, not measured).
- **Source:** D2.4; one change at a time against a named reference run.
- **Decided by:** proposed by R2 (02/12).
- **Status:** open (roadmap vote).
- **12/12: closed with option 1, retrain the reference at 224 px** (R2, without waiting for the remaining votes; R1 and R2 both voted for it). It is retrained in mixed precision with the 3.2/3.3 models (D3.7, 12/12), as `3.1_own_cnn_reference_224_mp_r2`, and becomes the reference that 3.2 and 3.3 must beat. At 224 px it has 1,490,516 parameters (1,229,396 at 180 px; the softmax layer grows with the image) [layer arithmetic, not run yet]. The 07/12 line below is superseded. Status: closed on 12/12.
- **07/12 proposal (for the meeting):** decide after 3.3. VGG16 had the resolution advantage (224 vs 180) and still did not win, so the confound does not threaten "frozen VGG16 is not better". It only matters if fine-tuned VGG16 beats the reference by more than 0.03: then run the reference at 224 px (~25 min) to separate model from resolution. Otherwise keep 180 px and state it (A11). Status: open.

### D3.7 Common protocol for phase 3 comparisons (on the roadmap for a vote)
- **Context:** from phase 3 on, each member trains a different model (D3.4). The comparison in the report is only fair if every run uses the same rules; otherwise a difference can come from the settings, not from the model.
- **Proposal (★):** same split and `selection.csv`; seed 42; the shared pipeline (D2.5); `make_callbacks` defaults (D2.6) unless the change being tested is a callback; at most 50 epochs; **float32 (no mixed precision)**, as in phase 2; model choice by **validation macro-F1** (D1.4); one change at a time against a named reference; every run logged with `log_experiment` in `experiments.csv`; test set untouched until 3.6.
- **Alternative:** the same protocol with **mixed precision for everyone** (`setup(mixed_precision=True)`): close to twice as fast on the T4 (the `src/colab.py` docstring's estimate, not measured here), but phase 2 ran in float32, so `baseline_cnn` would have to be re-run under it to keep accuracy and inference time comparable.
- **Assumptions:** the T4 quota is enough for float32 runs before 07/12; if not, switch everyone to mixed precision at once, never one run alone.
- **Source:** one change at a time against a named reference run; MLF sl. 5-7 (choose on validation, never on test).
- **In the code:** `notebooks/3.1_*` and `3.2_*` call `setup(mixed_precision=False)`. Note: `training_template.ipynb` still defaults to `mixed_precision=True`; whoever closes this decision should align it (the template is R4's).
- **Decided by:** proposed by R2 (02/12).
- **Status:** open (roadmap vote).
- **12/12:** every phase 2 and phase 3 run so far was float32 (3.1 reference, 3.2 VGG16, the five 3.1b runs). The default of `src.colab.setup()` was changed from `mixed_precision=True` to `False`, so the code matches the ★ and the runs; the notebooks already passed `False` explicitly, so nothing they produce changes. `training_template.ipynb` (R4) still calls `setup(mixed_precision=True)`, and also uses Adam, `config.IMG_SIZE` (224) for a from-scratch CNN and 30 epochs, all different from the runs: to align by R4. The vote is still open (one vote each way on 12/12). Mixed precision would only speed up the GPU arithmetic (never measured here), not improve accuracy, and switching now would need the reference and VGG16 re-run [Inferred].
- **12/12, re-runs:** a re-run under an existing `RUN_NAME` does **not** resume a finished run: `BackupAndRestore` deletes its backup when training ends, so the run starts from zero, its first epoch overwrites the saved best model (`ModelCheckpoint` starts with no "best"), and its epochs are appended to the old log. Every re-run gets a new `RUN_NAME` (for example `..._224_r2` or `..._v2`); the same name only resumes a run that was cut off. Source: Keras source (`BackupAndRestore.on_train_end`); `src/train.py`.
- **12/12, later the same day: closed with the alternative, mixed precision for everyone** (supersedes the first 12/12 line above, which had set the code default to float32).
  - **Decision:** every model the report compares is (re)trained in mixed precision (`mixed_float16`): the reference (re-run at 224 px, D3.6), VGG16 feature extraction (3.2, re-run), fine-tuning (3.3), and the efficiency (3.5) and final-test (3.6) notebooks. `setup()` defaults to mixed precision again. The rest of the protocol is unchanged.
  - **Why:** the T4's 16-bit arithmetic is faster, GPU time is the bottleneck six days before delivery, and the comparison stays fair because **all** compared models change together (option 2 of this decision). The re-runs were needed anyway: the reference moves to 224 px (D3.6), and re-running 3.2 in one session removes the resume caveat (D3.14).
  - **Exception:** the 3.1b ablation (D3.15) stays float32. Its three finished runs are float32, and the remaining ones (`depth5`, `px180`) must stay comparable with them. Its table keeps the 06/12 float32 reference (180 px).
  - **Run names:** every new run has `_mp` in its name (`3.1_own_cnn_<variant>_224_mp_r2`, `3.2_fe_vgg16_mp_r2`, `3.3_ft_vgg16_mp_r3`), so the float32 runs are not overwritten and stay in `experiments.csv` as history. 3.6 only takes mixed-precision runs as candidates, and never the 3.1b runs.
  - **Assumptions:** accuracy is about the same in mixed precision [Inferred, not measured here]; the speed-up is **not measured yet**: compare the ms/step that Colab prints for the new 3.2 run with the 06/12 run, and put the number in the report. Mixed precision is not class material (D0.5): the report needs one sentence on it. Keras wraps the optimizer in a `LossScaleOptimizer` automatically at compile (Keras source, `Trainer.compile`). Not tested on Colab yet: the first run checks that the augmentation and `Preprocess` layers work in float16.
  - **In the code:** `src/colab.py` (default); `setup(mixed_precision=True)`, `_mp` run names and `mixed_precision=True` in `log_experiment` in 3.1, 3.2 and 3.3; 3.5 candidate list; 3.6 candidate filter and `FINAL_RUN`. `training_template.ipynb` already used mixed precision (its other differences, Adam, 30 epochs and 224 px by default, are R4's to align).
  - **Decided by:** R2, 12/12, without waiting for the remaining votes (tight on time; the roadmap vote was 1–1). The 3.3 and 3.6 notebooks (R3) and 3.5 (R4) were edited by R2 for the same reason: tell R3 and R4.
  - **Status:** closed on 12/12 (mixed precision).

### D3.8 Own model with regularization (task 3.1, R2)
- **Proposal:** start from `baseline_cnn` (same architecture, augmentation, optimizer, callbacks, 180 px) and add **L2 weight regularization**, one value per run: 0.001 (the class value) and 0.0001; first, a `reference` run with no change, to check that the shared pipeline reproduces 0.662.
- **Alternatives:** batch normalization (not covered in class; would need its own justification, D0.5); more dropout (the reference already has 0.5 before the classifier); the class's strong augmentation (already tested: underfits, macro-F1 0.579).
- **Why:** `baseline_cnn` still shows a 7-point gap between train and validation (78% / 71%). L2 is the next remedy in the class order (MLF sl. 27-29). Two values bracket the risk of underfitting.
- **Assumptions:** the `reference` re-run lands within run-to-run noise of 0.662 (noise not yet measured: this run is the first estimate). With L2, the training loss includes the penalty and sits above the validation loss; that is expected (MLF sl. 29).
- **Source:** MLF sl. 22-33; DECISIONS "Validation results".
- **In the code:** `src/models.py` (`build_own_cnn`); `notebooks/3.1_own_model_r2.ipynb`.
- **Decided by:** R2, 02/12.
- **Status:** open until the runs; closes with the result.
- **06/12 result, run 1 of 3 (`3.1_own_cnn_reference_r2`, T4, float32):** accuracy 0.716, macro-F1 **0.662**, top-5 0.945, sister-species errors 32.1%, 0.391 ms per image, 1,229,396 parameters, 34 epochs. Flowers 0.810, leaves 0.552. Worst F1: *Cucurbita maxima* 0.302, *Calendula arvensis* 0.322, *Petrosedum rupestre* 0.391, *C. pepo* 0.404, *P. sediforme* 0.522. Train accuracy at the last epoch 0.782 vs val 0.715, so the ~7-point gap that L2 should narrow is confirmed.
  - *Run-to-run noise (A7):* for `baseline_cnn` the re-run moved macro-F1 by 0.000. For `class_cnn` it moved by +0.025 (see "Validation results", 06/12 addendum). With one seed per configuration, treat differences under ~0.03 macro-F1 as possibly noise [Inferred threshold, from these two pairs only].
  - *Next:* `VARIANT = "l2"`, then `"l2_small"`, each compared with this run.
  - *Source:* `notebooks/3.1_own_model_r2.ipynb` outputs (cells 8, 12, 13).

### D3.9 How feature extraction is implemented (task 3.2, R2)
- **Proposal:**
  - The pretrained base is **frozen** and called with `training=False`, so MobileNetV2's batch-normalization layers stay in inference mode.
  - **Preprocessing:** each base's own `preprocess_input`, inside the model, as a named layer (`Preprocess`), with no extra `/255` (CNN sl. 117).
  - **Head:** for VGG16, Flatten → Dense(256) → Dropout(0.5) → softmax, as in class. For MobileNetV2, GlobalAveragePooling → Dropout(0.5) → softmax, because Flatten on its 7×7×1280 output would put ~16 M weights in the first Dense layer.
  - **Augmentation:** light, in training only (D2.2). Because of it, images go through the base at every epoch; the "fast" variant (compute the features once, then train only the classifier) cannot use augmentation.
  - **Optimizer:** RMSprop 1e-4.
- **Alternatives:** precomputed features (faster, no augmentation: more overfitting expected, CNN sl. 111-113); the same GAP head for both bases (cleaner comparison of the bases, but no longer the class head for VGG16).
- **Assumptions:** the learning rate 1e-4 is **not from the slides**: it is the class's from-scratch rate, chosen as a starting point; tuning it is task 3.4 (R3). The different heads are a confound when comparing VGG16 with MobileNetV2: state it in the report, or vote the GAP head for both.
- **Parameter counts at 224 px** (counted by building the models, 02/12; no training): VGG16 + Flatten head 21.1 M in total, of which **6.43 M trainable** (almost all in the Dense(256) after Flatten); MobileNetV2 + GAP head 2.28 M in total, **25.6 k trainable**. For comparison, `baseline_cnn` has 1.23 M. The VGG16 head alone has 5× the reference's weights, which matters for the overfitting discussion.
- **Source:** CNN sl. 110-113, 117; `GRAD_CAM.py` (VGG16, `block5_conv3`).
- **In the code:** `src/models.py` (`build_feature_extractor`, `Preprocess`); `notebooks/3.2_feature_extraction_r2.ipynb`. To load a saved model, `import src.models` first, so the `Preprocess` layer is registered.
- **Decided by:** R2, 02/12.
- **Status:** open until the runs.
- **07/12 result, VGG16 (`3.2_fe_vgg16_r2`, T4, float32, 224 px, run on 06/12):** accuracy 0.677, macro-F1 **0.636**, top-5 0.930, sister-species errors **34.5%** (807 of 2,341), 4.51 ms per image, 21.1 M parameters (6.43 M trainable). Flowers 0.746, leaves 0.556. Worst F1: *Calendula arvensis* 0.246, *Cucurbita maxima* 0.404, *Petrosedum rupestre* 0.404, *C. pepo* 0.464, *P. sediforme* 0.502. Best epoch 9 by validation loss; `EarlyStopping` stopped at epoch 19.
  - *Against the reference (3.1 `reference`, 0.662):* −0.026 macro-F1, with 17× the parameters and 11.5× the inference time. The difference is inside the ~0.03 noise threshold (D3.8, D3.13), so the honest reading is **"not better"**, not "worse". The hypothesis of the notebook (ImageNet features help leaves and sister pairs) is **not confirmed**: leaves 0.556 vs 0.552, sister share 34.5% vs 32.1%.
  - *Overfitting of the head:* validation loss is lowest at epoch 9 (1.770) and rises to 1.96 while training loss falls to 0.87 (CNN sl. 102 pattern). The Flatten → Dense(256) head has 6.4 M trainable weights, 5× the whole reference network. At similar accuracy, its validation loss (1.77) is almost twice the reference's (0.96): the errors are made with high confidence [Inferred reading of the loss].
  - *Per species (F1 computed from the two confusion matrices in the notebook outputs, checked against the printed macro-F1 and worst-5 lists):* VGG16 is better on *Cucurbita maxima* (+0.10), *Tradescantia zebrina* (+0.07), *C. pepo* (+0.06), *Hypericum calycinum* (+0.04); worse on *Lamium galeobdolon* (−0.15), *L. purpureum* (−0.13), *Trifolium pratense* (−0.11), *Sedum album* (−0.09). Sister-species errors rise most in *Lamium* (3 → 51) and *Trifolium* (32 → 86); 43 *L. purpureum* photos go to *T. pratense* (21 in the reference). [Inferred reading:] frozen ImageNet features separate species by colour and overall shape (striped leaves, large fruits) but not by the fine detail that the scratch network learned from our photos (two purple flower heads). That is the argument for fine-tuning the top block (D3.10).
  - *Caveats:* (1) the run was resumed after a disconnect at epoch 8; epochs 1–7 are missing from the log, and the callbacks restarted their "best" values at epoch 8 (D3.14). Epochs 1–7 had a learning-rate cut (5e-5 at epoch 8), so their best validation loss may have been lower than 1.770; the saved checkpoint is the best of epochs 8–19. (2) Train accuracy fell from 0.746 (epoch 14) to 0.637 (epoch 16) while validation did not move; **not explained** (D3.14). It does not affect the restored weights (epoch 9). (3) `experiments.csv` row 7 says 12 epochs: it counts the CSV rows (epochs 8–19), not the 19 epochs run. (4) VGG16 runs at 224 px, the reference at 180 px (D3.6 still open, A11).
  - *What it means for the plan:* (a) fine-tuning (3.3, D3.10) starts from `models/3.2_fe_vgg16_r2.keras` as planned; (b) the head overfits, which supports the GAP head as a D3.9 alternative for VGG16 (one extra run, ~40 min of T4, estimate) if the group wants the bases compared with the same head; (c) MobileNetV2 (D3.2) already uses GAP.
  - *Source:* `notebooks/3.2_feature_extraction_r2.ipynb` outputs (cells 7, 8, 10, 12, 13); `logs/3.2_fe_vgg16_r2.csv` on Drive (read 07/12).
  - *Recorded by:* R? (with Claude), 07/12.

### D3.5 Class imbalance
- **Decision:** no class weights or oversampling: the training set is already balanced by the 1,000-photo cap (885 to 1,000 per species, at most 1.13×). The imbalance that remains, in validation and test (111 to 766), is handled with macro-F1 (D1.4).
- **Alternatives:** class weights (the roadmap's original suggestion, written before the cap); oversampling (risk of memorizing rare photos); focal loss (one more hyperparameter).
- **Why:** with a balanced training set, weighting the loss would change almost nothing.
- **Assumptions:** the 1,000-photo cap stays; if it changes, this decision reopens. Roadmap task 3.7 becomes optional.
- **Source:** D1.5 (cap) and D1.4 (macro-F1); `data/README.md` (counts per species).
- **Decided by:** proposed by R1 in the roadmap (30/11); closed in the roadmap review of 02/12.
- **Status:** closed on 02/12.

### D3.2 Pretrained model
- **Proposal:** VGG16 (the class network) and MobileNetV2 (light), compared: heavy vs light gives the accuracy vs efficiency trade-off the assignment asks for.
- **Alternatives:** MobileNetV2 or EfficientNetB0 only (not taught in class); ResNet50 (the class calls ResNet "the default choice in practice", CNNs_TF2 slide 80; used in the Pl@ntNet-300K paper).
- **Assumptions:** there is GPU time for two models before 7/12; if not, VGG16 stays, because the phase 4 Grad-CAM uses it.
- **Source:** CNNs_TF2 slides 110–113 (feature extraction, then fine-tuning) and 117; `GRAD_CAM.py` (VGG16, `block5_conv3`).
- **In the code:** `src/models.py` (`build_feature_extractor(base="vgg16" | "mobilenetv2")`); `notebooks/3.2_feature_extraction_r2.ipynb` runs VGG16 first (02/12, R2). Implementation details: D3.9.
- **Decided by:** proposed by R1 in the roadmap (30/11).
- **Status:** open.
- **07/12 addendum:** VGG16 ran (D3.9, 07/12 result: macro-F1 0.636). MobileNetV2 has not run. New proposal D0.5 (stay inside class material): **VGG16 only, drop MobileNetV2**; the trade-off is shown by own CNN vs VGG16. To vote in the next meeting.

### Phase 3 gaps found on 06/12 (proposals below, for a vote in the roadmap)

A review of the phase 3 plan on 06/12 found that only tasks 3.1 and 3.2 had code. Tasks 3.3 to 3.6 had no code and no recorded decision, and 3.6 (the only use of the test set) is where a mistake costs the most. The entries D3.3, D3.4 and D3.10 to D3.13 and D4.3 below are **proposals**. Each one is on the roadmap with its options. The code exists so the group can vote on something concrete, but **nothing in it is final until the vote**.

| Gap | Proposal | Code (06/12, not run yet) |
|---|---|---|
| No fine-tuning code or settings (3.3) | D3.10 | `src/models.py` (`prepare_fine_tuning`, `find_base`); `notebooks/3.3_fine_tuning_r3.ipynb` |
| No test evaluation, no "new photographers" subset (3.6, 4.7) | D3.11 | `src/data.py` (`seen_photographer`); `src/evaluate.py` (`final_test_evaluation`); `notebooks/3.6_final_evaluation_r3.ipynb` |
| No file size or batch-1 latency (3.5) | D3.12 | `src/evaluate.py` (`file_size_mb`, `latency_ms`); `notebooks/3.5_efficiency_r4.ipynb` |
| No rule for near-ties when choosing the final model | D3.13 | the selection cells of the 3.6 notebook |
| D3.3 and D3.4 only in the roadmap, not here | D3.3, D3.4 | none |
| The class `GRAD_CAM.py` cannot reach `block5_conv3` in our models | D4.3 | `src/gradcam.py` |
| The D3.6 ★ option (`baseline_cnn` at 224 px) has no run in any notebook | note under D3.6 below | none: R2's notebook, R2's call |

- **Decided by:** gaps found and proposals written by R? with Claude, 06/12, at the group's request ("prepare the proposals, put them to a group decision").
- **Process note:** the user asked to skip the short branch for this `src/` change (D0.1 05/12 addendum), so it goes to `main` directly. The new functions only add code: no existing function changed behaviour, so the 3.1 and 3.2 runs are unaffected.

### D3.3 Hyperparameter tuning (recorded from the roadmap)
- **Proposal (roadmap ★):** a manual, guided search with few runs, each logged. **Scope proposed on 06/12:** tune only the **learning rate of feature extraction** (1e-4 is not from the slides, D3.9), with at most 2 extra values (3e-4 and 3e-5), on the best 3.2 base, before fine-tuning.
- **Alternatives:** KerasTuner (random or Hyperband: systematic but uses a lot of GPU); grid search (rejected in the roadmap: too many runs); tuning nothing (then 1e-4 must be defended as an untested assumption).
- **Why:** each extra run costs ~1 h of T4 (estimate). The learning rate is the one setting the group took from a different context (from-scratch training), and the W6 notes say it is the most sensitive one.
- **Assumptions:** the tuning uses validation only. With 2–3 values, the risk of overfitting the validation set (MLF sl. 5–6) stays small.
- **Source:** roadmap D3.3; W6 notes (learning rate); D3.9.
- **Decided by:** proposed in the roadmap; scope proposed 06/12 (R? with Claude).
- **Status:** open (roadmap vote).
- **07/12 proposal (for the meeting):** **no tuning runs** (task 3.4 closes without a notebook). Tuning the 3.2 learning rate has little value now that frozen VGG16 is below the reference; the rates stay justified by the class and the runs (1e-4 class, 1e-3 own CNN, 1e-5 fine-tuning). Fallback: 2 learning rates on the 3.3 fine-tuning only if its curves show a clear learning-rate problem (flat curves = too low; validation worse from the first epochs = too high). This also answers why there is no `3.4` notebook. Status: open.

### D3.4 How the modelling work is split (recorded from the roadmap)
- **Proposal (roadmap ★):** each member trains one variant. Current split: 3.1 and 3.2 R2, 3.3 R3, 3.4 R3, 3.5 R4, 3.6 R3. R1 and R5 have no phase 3 run. Suggestion: R1 runs the D3.6 reference at 224 px or one D3.3 value; R5 runs 3.5 with R4. Individual grades depend on visible contributions (Syllabus, "Assessment").
- **Alternative:** two members model, three evaluate and write (fewer duplicated runs, less visible contributions).
- **Status:** open (roadmap vote).

### D3.10 Fine-tuning settings (task 3.3, R3) (proposal, 06/12)
- **Proposal:** start from the best 3.2 checkpoint (`models/3.2_fe_<base>_r2.keras`). Unfreeze only the **top block** of the base (VGG16: `block5_conv1` to the end, the last 3 convolutions, ~7.1 M weights; MobileNetV2: `block_16_expand` to the end). Keep BatchNorm frozen and in inference mode. Recompile with **RMSprop 1e-5** (1/10 of the 3.2 rate). Everything else as in 3.2: 224 px, light augmentation, `make_callbacks` defaults, ≤50 epochs, float32.
- **Alternatives:** unfreeze blocks 4–5 (more capacity, more overfitting risk with 20k photos); unfreeze the whole base (rejected: the class says "a few top layers", CNN sl. 111); a learning rate of 1e-4 (the 3.2 rate: risks destroying the pretrained features); Adam (a second change against 3.2).
- **Why:** this is the class order (CNN sl. 111–113): train the head on a frozen base first, so its large initial errors do not reach the pretrained weights; then adjust only the most task-specific layers. One change against 3.2 (which layers train, at a lower rate) keeps the comparison clean.
- **Assumptions:** 1e-5 is standard practice, **not from the slides** [Inferred]. The ~7 M unfrozen weights may overfit: the 3.3 notebook compares the train–val gap before and after. If MobileNetV2 is dropped (D3.2), only the VGG16 run is needed.
- **Source:** CNN sl. 110–113; D3.9.
- **In the code:** `src/models.py` (`FINE_TUNE_FROM`, `find_base`, `prepare_fine_tuning`); `notebooks/3.3_fine_tuning_r3.ipynb` (R3's notebook, prepared for R3; R3 may change it).
- **Status:** open (roadmap vote). Closes with the 3.3 result.

### D3.11 Final evaluation protocol: the test set, once (tasks 3.6 and 4.7, R3) (proposal, 06/12)
- **Proposal:** one function, `final_test_evaluation`, is the only code that reads the test set. It evaluates the chosen model on **all 7,250 test photos** and on the **6,484 photos from new photographers** (authors with no train photo of the same species). It writes the metrics (macro-F1, accuracy, top-5, sister-species error share, per species, per organ, confusion matrix) to `results/tables/TEST_<run>*` on Drive. It also writes a marker file and **refuses a second run** for the same model.
- **Alternatives:** evaluate in a notebook cell by hand (rejected: easy to re-run after a change, which is a second look at the test set); only the full test set (rejected: D1.5 "Evaluation" requires both).
- **Why:** the test number is the project's final result only if nothing was tuned on it (MLF sl. 5–7; D2.1; D1.5 "Evaluation"). A guard in code is more reliable than a rule in a document.
- **Assumptions:** "new photographer" uses the same definition as `01a` (cells 17, 36, 40). Checked on 06/12 on `data/selection.csv`: 11.2% of val and 10.6% of test are "seen". That leaves 6,484 test photos, at least 85 per species. With 85 photos the per-species F1 is noisier than with ≥111, so per-species claims on this subset need care. `force=True` exists only for a crash before anyone saw the numbers, and its use must be written here.
- **Source:** D1.5 "Evaluation"; "Data leakage"; MLF sl. 7.
- **In the code:** `src/data.py` (`seen_photographer`); `src/evaluate.py` (`final_test_evaluation`); `notebooks/3.6_final_evaluation_r3.ipynb`. Tested on 06/12 with a fake model, no TensorFlow: the files, the subset sizes and the organ counts (4,643 flower and 2,350 leaf) are correct, and the second run is refused.
- **Status:** open (roadmap vote).

### D3.12 Efficiency measures (task 3.5, R4) (proposal, 06/12)
- **Proposal:** for every candidate model, in **one notebook, one session, one machine**: parameters (total / trainable), `.keras` file size (MB), **latency with batch 1** (median of 50 passes, ms), and throughput with batch 32 (ms per image). The results are joined with the validation metrics in `results/tables/3.5_efficiency.csv`.
- **Alternatives:** only `infer_ms` from the training notebooks (rejected: measured in different sessions, batch 32 only, warm-up included, A3); measuring on a phone (rejected: no time, and it is not class material).
- **Why:** the assignment counts "memory and running time" as evaluation measures and asks for the accuracy vs efficiency trade-off. Batch 1 is the closest proxy for "one photo in an app". Times measured on different machines cannot be compared.
- **Assumptions:** a Colab T4 latency is not a phone latency: the report says "relative cost on one GPU", not "runs in X ms on a phone". It uses random images, so no data is touched.
- **Source:** assignment ("Evaluation measure(s)", "Approach"); roadmap task 3.5; A3.
- **In the code:** `src/evaluate.py` (`file_size_mb`, `latency_ms`); `notebooks/3.5_efficiency_r4.ipynb`.
- **Status:** open (roadmap vote).

### D3.13 How the final model is chosen when scores are close (task 3.6) (proposal, 06/12)
- **Proposal:** choose by **validation macro-F1** (D1.4). If the best models are within **0.03** of each other, choose the **cheaper** one (lower batch-1 latency, then smaller file, from D3.12). The group writes its choice in the roadmap before the 3.6 notebook runs.
- **Alternatives:** always the highest validation score (rejected: with one seed per run, a 0.01 difference may be noise, and choosing on noise overfits validation); 2 seeds for the top 2 candidates (more reliable, ~2 extra T4 hours); macro-F1 alone, ignoring cost (does not use the efficiency trade-off the assignment asks for).
- **Why:** the 0.03 comes from the only two repeated runs: `baseline_cnn` moved by 0.000, `class_cnn` by +0.025 (D3.8; "Validation results", 06/12 addendum). Within that margin the scores do not separate the models, and cost does.
- **Assumptions:** the 0.03 threshold rests on two pairs of runs only [Inferred]. If more repeats show a different noise level, the threshold changes before 3.6, never after.
- **Source:** D1.4; D3.8; MLF sl. 5–6 (overfitting the validation set by repeated choices).
- **In the code:** `notebooks/3.6_final_evaluation_r3.ipynb` (step 1 cells).
- **Status:** open (roadmap vote).

### D3.14 Resuming a run after a Colab disconnect (found on 07/12)
- **What happened:** `3.2_fe_vgg16_r2` was resumed with `BackupAndRestore` at epoch 8. On Drive, the `.keras` file was created on 06/12 at 02:14 (first session) and the CSV log at 20:59 (second session). The log holds only epochs 8–19.
- **Why it matters:** `BackupAndRestore` restores the weights, the optimizer (so the learning rate) and the epoch number, but **not the state of the other callbacks** [from how Keras 3 implements `BackupAndRestore`; consistent with this run]. After the resume, `ModelCheckpoint` and `EarlyStopping` started again from "no best yet": epoch 8 overwrote the saved model, and patience counted from epoch 8. A better epoch from the first session would be lost without warning. The CSV rows of the first session were probably never flushed to Drive before the runtime died [Inferred].
- **Second anomaly, not explained:** train accuracy and loss got worse at epochs 15–16 (0.746 → 0.637; 0.87 → 1.48) while the learning rate was going down and validation did not change. Not seen in any other run. Possible causes not checked: an input-pipeline problem in the training cache after many hours, or a fault on the T4 [Inferred, not tested].
- **Proposal (open, R4 as owner of the shared code, R1 for review):**
  1. Record in each notebook's conclusion whether the run was resumed, and at which epoch.
  2. In `make_callbacks`, when the CSV log already exists, read its best `val_loss` and pass it to `ModelCheckpoint(initial_value_threshold=...)`, so a resume can never overwrite a better model. Not written yet: code change, needs a branch and PR (D0.1 05/12 addendum).
  3. If the 3.2 number matters for the report's argument, re-run it in one session (~40 min of T4, estimate). Otherwise report it with the caveat.
- **Alternatives:** do nothing and state the caveat (cheapest; the conclusion "not better than the reference" holds for every epoch 8–19, all below 0.716 validation accuracy).
- **Source:** `notebooks/3.2_feature_extraction_r2.ipynb` cell 8 output; Drive file dates and `logs/3.2_fe_vgg16_r2.csv` (read 07/12); `src/train.py`.
- **Status:** open (proposal, 07/12).
- **07/12, re-run or not (asked by the group):** recommendation **not to re-run** now: the conclusion holds for every logged epoch; the checkpoint used by 3.3 (epoch 9) is before the epoch 15–16 anomaly, and 3.3 retrains the head anyway; ~40 min of T4 go better to 3.3. Re-run only if T4 quota is left after 3.3 or the report needs a clean 3.2 curve figure; then do it **before** 3.3 and under a **new** `RUN_NAME` (e.g. `3.2_fe_vgg16_r2_rerun`), never the old one, which would resume the broken run (README, `RUN_NAME` rule). The 3.1 and 3.2 notebook conclusions were filled in on 07/12 (text review T6).

### D3.15 Ablation: class CNN vs our CNN, one change at a time (proposal, 08/12)
- **Context:** `baseline_cnn`, the from-scratch reference (D2.3), is not the class CNN (CNN sl. 91–108). Phase 2 compared them (`class_cnn` 0.579, re-run 0.604, vs `baseline_cnn` 0.662 macro-F1), but the two runs differ in **five** things at once, so they cannot say which difference matters: (a) 4 vs 5 convolutions (32-64-128-128 vs 32-64-128-256-256); (b) 150 vs 180 px; (c) Dense(512) head vs none; (d) training schedule (RMSprop 1e-4 fixed, patience 15, ≤100 epochs vs 1e-3 + `ReduceLROnPlateau`, patience 10, ≤50 epochs); (e) class vs light augmentation. The report must justify the deviations, not only state that ours scored higher.
- **Proposal:** a one-off ablation from the class end. Start `class_cnn_light` = the class network and schedule exactly as taught, with the reference's light augmentation (same pipeline, seed, callbacks helper and evaluation as `baseline_cnn`). Then one variant per deviation: `depth5` (a), `px180` (b), `no_dense` (c), `lr1e3` (d). (e) needs no run: phase 2 `class_cnn` vs `class_cnn_light` differ only in augmentation. With all four changes (a)–(d) the network **is** `baseline_cnn`, so the ablation links the two models of the report.
- **Decision rule, fixed before the runs:** if `class_cnn_light` beats `baseline_cnn` (3.1 `reference` run, 0.662) by **0.03 or more** macro-F1, propose it as the new reference; otherwise keep `baseline_cnn` and use the ablation table as the justification of its deviations. Differences under 0.03 are treated as noise (D3.13; A7). Either outcome goes to a group vote.
- **Alternatives:** (1) cite only the phase 2 comparison (no GPU cost, but it cannot attribute the gap; rejected because the report and the defense need "why each deviation"); (2) give the class CNN the reference's callbacks too (the request as first written; rejected: with 1e-4 and `ReduceLROnPlateau` the class CNN's rate fell to 7.8e-7 and it stalled at 0.505, and a 50-epoch cap would cut runs that needed 58–84 epochs, so it would handicap the class model); (3) change one thing at a time from the `baseline_cnn` end instead (equally valid; the class end was chosen because the question is "why did we move away from the class model"); (4) a full factorial of the 4 changes (16 runs, would show interactions; far beyond the T4 budget).
- **Why (d) is bundled:** learning rate, `ReduceLROnPlateau`, patience and epoch cap were set together for each model, and splitting them would add runs whose settings nobody chose for a reason. The report must say that (d) is a bundle.
- **Assumptions:**
  - One seed per run; differences under ~0.03 macro-F1 are noise (two repeated runs only: 0.000 and +0.025).
  - Single changes from the class end do not show interactions (a change may help only together with another one).
  - `infer_ms` comes from separate sessions, so it is a rough guide; comparable latency is the 3.5 notebook's job (D3.12).
  - GPU cost about 20–35 min per run, ~2–2.5 h for all five [estimate from the phase 2 run lengths, not measured]. Fine-tuning (3.3) has priority. Run order: `class_cnn_light` (needed for the decision), `lr1e3`, `no_dense`, `depth5`, `px180`.
- **Parameters (checked offline 08/12 by layer arithmetic):** the arithmetic reproduces `baseline_cnn` exactly (1,229,396) and `class_cnn` (3,462,868). Variants: `class_cnn_light` and `lr1e3` 3,462,868; `depth5` 4,266,068; `px180` 5,560,020 (the Dense(512) layer grows with the input); `no_dense` 366,292. The notebook asserts these counts.
- **Class-only check (D0.5):** convolutions, max pooling, Dropout, Dense, RMSprop, EarlyStopping and `ReduceLROnPlateau` are all class material (CNN sl. 91–108; MLF sl. 31–33; CB sl. 3–8). Nothing new is introduced.
- **Source:** CNN sl. 91–108 (the class network and its training); MLF sl. 35 (workflow: baseline, then improve on validation); DECISIONS "Validation results" (phase 2 numbers and the `ReduceLROnPlateau` finding), D2.2, D2.3, D3.7, D3.13; group request of 08/12.
- **In the code:** `src/models.py` `build_class_variant` (new; `build_baseline_cnn` and `build_class_cnn` untouched, so phase 2 and 3.1 stay reproducible); `notebooks/3.1b_class_vs_own_ablation_r2.ipynb` (one `VARIANT` per run; the last cells build the table and print the decision from the rule above; table saved to Drive `results/tables/3.1b_ablation_table.csv`, curves to `results/figures/3.1b_ablation_<variant>_r2_curves.png`). Validation only: the notebook never loads the test set.
- **Result:** not run yet. No numbers until the runs; fill in from the notebook's table cell.
  - *08/12, `class_cnn_light` run (`3.1b_ablation_class_cnn_light_r2`, 74 epochs, best val loss at epoch 59):* val macro-F1 **0.596**, top-5 0.932, accuracy 0.639, train-val accuracy gap +0.067 and val loss 1.133 at the best epoch, sister-species error share 0.297, 0.27 ms/image; flower 0.722 vs leaf 0.499 accuracy. Against `baseline_cnn` (0.662): **−0.067, beyond noise**, so under the rule above the proposal is to **keep `baseline_cnn`** (group vote pending). Variant (e) at no cost: phase 2 `class_cnn` (class augmentation) 0.579 / re-run 0.604 vs 0.596 here, a difference of −0.017 / +0.008, which is **noise**. Augmentation strength therefore does **not** explain the gap; the earlier expectation that (d) and (e) would carry most of it is half wrong already. The gap must come from (a)–(d). Curves: validation loss flattens around 1.2–1.3 from about epoch 30 and is noisy (single epochs from 1.13 to 1.41) while training loss keeps falling, so this is mild overfitting with a plateau, not the underfitting phase 2 saw with class augmentation (gap 0.008 there, 0.067 here). The best-epoch value 1.133 is partly a favourable dip in a noisy curve. Still to run: `lr1e3`, `no_dense`, `depth5`, `px180`.
  - *08/12, `lr1e3` run (`3.1b_ablation_lr1e3_r2`, deviation (d) only, 31 epochs, best val loss at epoch 21):* val macro-F1 **0.630**, top-5 0.933, accuracy 0.686, train-val gap +0.028 and val loss 1.087 at the best epoch, sister-species error share 0.304, 0.30 ms/image, 12.3 min of training (26.3 for `class_cnn_light`); flower 0.778 vs leaf 0.534 accuracy. Against `class_cnn_light`: **+0.034, just beyond the 0.03 noise level**, so the schedule probably matters, but on one seed this is a borderline result, not a firm one. It closes about half of the 0.067 gap; the remaining **0.032** to `baseline_cnn` (also borderline) must come from the architecture and input changes (a)–(c). Top-5 does not move (0.932 → 0.933): the faster schedule improves which of the plausible species ranks first, not whether the right one is among the five. Curves: with 1e-3 the validation loss swings widely (1.27–1.96) for the first 16 epochs; it settles only after the rate has been halved twice, and the best epoch comes at 1.25e-4. The rate schedule is reconstructed from the validation losses and the callback settings (factor 0.5, patience 3), since the CSV log does not record it: 1e-3 until epoch 11, then 5e-4, 2.5e-4 from 17, 1.25e-4 from 20, down to 1.6e-5 at the end. The two jumps in training accuracy at epochs 12 and 17 match the first two halvings. This fits the class advice to start with a larger rate and reduce it near a solution (W6 notes), and it explains the phase 2 finding: `ReduceLROnPlateau` hurt the class CNN when it started at 1e-4, not when it starts at 1e-3. Because (d) is a bundle, the run cannot say whether the higher starting rate or the reductions did the work. Reaching a better model in half the epochs and half the GPU time is also an efficiency point for the report. Still to run: `no_dense`, `depth5`, `px180`.
  - *08/12, `no_dense` run (`3.1b_ablation_no_dense_r2`, deviation (c) only, 77 epochs, best val loss at epoch 62):* val macro-F1 **0.590**, top-5 0.921, accuracy 0.637, train-val gap +0.003 and val loss 1.161 at the best epoch, sister-species error share 0.265, 0.27 ms/image, 25.6 min of training; flower 0.728 vs leaf 0.488 accuracy. Against `class_cnn_light`: **−0.006, noise**, with **9.5× fewer parameters** (366,292 vs 3,462,868). The Dense(512) layer holds 3.2 M of the class CNN's 3.46 M weights and adds nothing measurable to macro-F1 (top-5 −0.011, also within noise). So deviation (c) is justified by **efficiency, not accuracy**: same quality for a tenth of the parameters, which serves the assignment's accuracy-vs-efficiency trade-off. Curves: training and validation accuracy stay together almost to the end (gap +0.003 at the best epoch), so without the dense layer the network no longer overfits; validation loss is very noisy (one spike near 2.0 around epoch 43) and training loss is still falling slowly when early stopping ends the run, the same slow-learning pattern as `class_cnn_light` at 1e-4. Possible interaction, not tested: a network this small may gain more from the faster schedule (d) than the full class CNN did; single changes cannot show this (assumption above). The fruit (0.311) and bark (0.261) drops rest on 132 and 23 photos and are not interpretable. With (c) and (e) ruled out as accuracy drivers, the remaining **0.032** gap after (d) must come from (a) depth, (b) 180 px, or interactions between changes. Still to run: `depth5`, `px180`.
  - *12/12 wording correction:* the lines above call deviation (e) "augmentation strength" (class vs light). Both rotate up to about the same angle (±40° vs ±36°: Keras `RandomRotation(0.1)` is a fraction of a full turn) and zoom the same; the difference is the class's **20% shifts** (and the fill mode). So (e) reads: *adding 20% shifts changes nothing beyond noise* (0.579 / 0.604 vs 0.596). See the D2.2 12/12 line.
- **Decided by:** requested by the group on 08/12; design proposed by R2 (with Claude), 08/12. Needs a group vote (design, and later the result).
- **Status:** open (proposal, 08/12). Related: D2.3 (reference), D3.6 (resolution: `px180` gives a from-scratch 150 vs 180 comparison, which D2.4 asked for).

## Phase 4 · Error analysis

### D4.3 Grad-CAM on our models (task 4.4, R2) (proposal, 06/12)
- **Proposal:** use `src/gradcam.py` instead of the class's `GRAD_CAM.py` as it is. The method is the same (gradient of the class score with respect to `block5_conv3`, channel weights, ReLU, normalisation). Only how the code reaches the layer changes.
- **Why:** in our models VGG16 is a model nested inside ours (`build_feature_extractor`), so `model.get_layer("block5_conv3")`, which the class script uses, does not exist at the top level. `grad_cam` runs the model in three parts (preprocessing, base, head) so the gradient reaches the nested layer. With a frozen base, the tape must watch the input, or the gradient is empty.
- **Alternatives:** rebuild the model flat, without nesting (changes the saved checkpoints); use only `GRAD_CAM.py` on plain ImageNet VGG16 (shows ImageNet's attention, not our model's).
- **Assumptions:** the layers after the base form one chain (true for both heads). **Not run yet**: check it on the first VGG16 checkpoint (heatmap on a correct, clearly framed flower should cover the flower) before using it in the report.
- **Source:** CNN sl. 115–124; `GRAD_CAM.py`; D1.5 "Backgrounds" (pots and indoor scenes to check).
- **In the code:** `src/gradcam.py` (`grad_cam`, `overlay`).
- **Status:** open (proposal; R2 to confirm when running 4.4).

## Review of R1 (Data) · 02/12

Review of the R1 work (roadmap tasks 1.2, 1.3, 1.6, 2.1, 2.2, 2.3), against the assignment, the class material, the roadmap and the repo, by R2.

**Verdict:** R1 is complete for phases 1 and 2. Task 5.5 (dataset link in the report) is due in week 7. The data work is sound: a reproducible species rule, no strict leakage, the photographer leak measured, and the test set never used to evaluate a model. R1 also covered work beyond the role (the four phase 2 runs, the error-analysis evidence, this log and the defense questions).

| # | Finding | Fix | Where |
|---|---|---|---|
| 1 | The reference model `baseline_cnn` existed only in git history (`be29902`): commit `1e00ff6` replaced it with `class_cnn` in `02_baseline_cnn.ipynb` | Restored exactly as `build_baseline_cnn()` | `src/models.py`; D2.3 |
| 2 | Task 2.1: the pipeline lived only inside `02_baseline_cnn.ipynb`; `training_template.ipynb` imported a `make_datasets` that did not exist | Pipeline moved to `src/data.py`, plus a guard that refuses the test split | D2.5 |
| 3 | `src/config.py` redefined `DRIVE_DIR` at the end, undoing the Drive-shortcut lookup | Override removed; `EXPERIMENTS_CSV` added | `src/config.py` |
| 4 | `02_baseline_cnn.ipynb` cloned the merged branch `feature/data-and-baseline` | Clones `main` (only that cell changed; outputs kept) | `02_baseline_cnn.ipynb`, cell 2 |
| 5 | D2.2 and D2.3 "In the code" described only the class CNN; "63% and 62%" in the text vs 63% / 63% in the table; README said 96% *T. zebrina* leaves, the notebooks say 95% | Corrected | D2.2, D2.3, "Validation results"; `README.md` |
| 6 | Two callback helpers with different defaults | `make_callbacks` for all new runs; `get_callbacks` kept as legacy | D2.6 |
| 7 | `src/models.py` and `src/evaluate.py` were empty | Filled: phase 2 networks, 3.1/3.2 builders, the D1.4 metrics | `src/models.py`, `src/evaluate.py` |
| 8 | `src/data.py` repeated `ORGANS`, `TRAIN_CAP` and `SEED` from `config.py` | Now read from `config.py` | `src/data.py` |
| 9 | `data/README.md` hard-coded the owner's Drive path | Points to `setup()` and `make_datasets` | `data/README.md` |

Left as they are, on purpose:
- The paths hard-coded in `02_baseline_cnn.ipynb`'s own cells: it is R1's notebook and the record of the phase 2 runs (one notebook per person, README). New notebooks use `src.config`.
- The 23 MB `01_exploration.ipynb`: its image outputs are evidence for 1.6. Packaging is D5.4 (R4).
- R1's roadmap comment on D2.2 says "validation 55%" for `class_cnn_noreg`; the log says 54% (0.548). R1 to correct that comment.

## Roadmap review of 02/12

Changes made to the roadmap after checking it against the assignment, the class slides and the repo (details in each roadmap item's "Revisão 02/12" box):
- Defense date corrected to 4 January 2027, 18:00, Teams (it said February).
- Closed: D1.4, D2.1, D2.2, D2.3, D2.4, D3.5 and D5.3 (report language, already decided on 30/11). Tasks 1.1, 2.3, 2.4, 2.5 and 2.6 ticked.
- New tasks: 2.7 (fix the shared code: `make_datasets` missing in `src/data.py`, two callback helpers, `DRIVE_DIR` overwritten at the end of `src/config.py`) and 4.7 (test on the full test set and on new photographers only).
- D3.2: VGG16 no longer marked as not recommended. D4.1: "performance by number of photos" kept, but counting validation and test photos (training is balanced).
- **Requested by:** R2, on 02/12.
- **Second update, 02/12 (R2, after the R1 review):** added D3.6 (reference CNN and its resolution) and D3.7 (common protocol for phase 3) to the roadmap for a vote; review notes on tasks 2.7, 3.1 and 3.2 and on D3.1/D3.2; file names updated (`DECISIONS.md`, `training_template.ipynb`).


## Text review of 07/12 (every project text against the assignment and the class)

Requested by the group on 07/12 ("review every text, cross-check with the guidelines"). Read: `README.md`, `data/README.md`, `report/01_task_definition.md`, this file, the markdown of every notebook, `src/` docstrings, and the group-folder documents. Fixed now (documentation only) or listed for the owner.

| # | Where | Problem | Against | Action |
|---|---|---|---|---|
| T1 | `README.md` index and tree | Missing notebooks 3.3, 3.5, 3.6 and `src/gradcam.py`, `src/plots.py` | — | Fixed 07/12 |
| T2 | `README.md`, Colab step 3 | Said `setup()` "turns on mixed precision"; the phase 3 notebooks call `setup(mixed_precision=False)` (D3.7 ★) | D3.7 | Fixed 07/12: "optionally" |
| T3 | D2.4 vs D2.3 / 3.1 | D2.4 (closed) says 150 px for scratch CNNs, but the reference and the 3.1 runs are at 180 px, and VGG16 at 224 px | D2.4; one change at a time | Open in D3.6: decide in the meeting |
| T4 | D3.2, D3.9, D3.10, `3.2` and `3.3` notebook text, `3.5` candidates, `src/models.py` | MobileNetV2 and the GAP head are not class material | Group request 07/12; CNN sl. 78–80, 110–113 | D0.5 proposal |
| T5 | `training_template.ipynb` (R4) | Uses mixed precision, Adam, global average pooling, 224 px for a scratch CNN: none of these is the group protocol or class material | D3.7, D0.5 | Owner (R4) after the vote |
| T6 | `3.1` and `3.2` notebooks, header cells | Still say "Status (02/12): code ready, not run yet"; the "Conclusions" tables are empty although both runs finished | Decision-log rule (header of this file) | Owner (R2): fill in from D3.8 and D3.9 (07/12) |
| T7 | `experiments.csv` (Drive), rows 1–4 | Author column has a member's name (public repo prints it in notebook outputs) | README, "No personal names" | Owner of the Drive file: replace with R1; outputs already scrubbed |
| T8 | `experiments.csv`, 3.2 row | `epochs` = 12 (CSV rows after the resume), the run had 19 epochs | D3.14 | Note in D3.9; fix the row by hand |
| T9 | `report/01_task_definition.md` | Good against the assignment (input/output, real problem, scope argued both ways). Missing: one sentence on *why it matters* beyond apps (e.g. look-alike species in the field), and the word count to fit 5 pages: ~330 words now, keep it under ~450 | Assignment "Task definition" | R5 |
| T10 | Report plan ("Report kit") | No section yet for "Evaluation", "Approach" and "Error analysis"; the take-away message the assignment asks for is not written anywhere | Assignment, four points | R5: draft from D1.4, D3.9, D3.14 and the "Leitura dos resultados" page |
| T11 | Report kit, A10 | Lists MobileNetV2 as a possible exception | D0.5 | Update when D0.5 is voted |
| T12 | `data/README.md` | "License: CC BY 4.0" is the dataset record; the images themselves are mostly CC BY-SA (305,614 of 306,087, `01a` §4.4). Not wrong, but the report must cite both correctly | `01a` | R5, in the report |
| T13 | Group guidelines file (not in git) | Says the class example's resolution decision is "150 px for scratch"; same conflict as T3 | — | Update the group-folder copy after D3.6 |

- **Not a problem (checked):** no number in `README.md`, `data/README.md` or the report draft contradicts the notebooks; the test set is never read by any notebook that ran (only metadata counts in `01`/`01a`); augmentation is train-only in every model; no statistic is computed on val/test.
- **Recorded by:** R? (with Claude), 07/12.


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

### D5.4 What goes in the submission zip (R4)
- **Proposal:** source code (`src/`, `notebooks/` with their outputs, `requirements*.txt`, `README.md`, `DECISIONS.md`), `results/figures` and `results/tables`, the report as a PDF, and the dataset **link** (Zenodo record 10419064 + `data/selection.csv`, which lists every image used). No images, no model weights.
- **Alternatives:** clear the notebook outputs (rejected: they are the evidence for every number in the report); include the 4.7 GB image zip (rejected: too large; the assignment asks for a link).
- **Assumptions:** Moodle/Turnitin accepts a zip of ~25-30 MB (`01_exploration.ipynb` alone is 23 MB). **Not checked**: confirm the upload limit around 15/12, together with the Turnitin activity check. If it is too small, clear only `01_exploration`'s image outputs and say so in the README.
- **Source:** assignment (delivery rules); "Submission and defense" above.
- **Decided by:** proposed by R2 (02/12) for R4/R5.
- **Status:** open.

### D5.5 How the teacher reproduces the results (on the roadmap for a vote; R4/R5)
- **Context:** as of 02/12, the teacher could not run the notebooks from the zip alone, for three reasons:
  1. **Data:** the images are in the group's private Drive folder. The public route exists but is not documented: `00_download_data.ipynb` downloads only our 20 species from Zenodo into the runner's own `MyDrive/plantnet_dlnn26`, and `src/config.py` falls back to exactly that folder.
  2. **Code:** every notebook clones `main` from GitHub, not the code in the zip. If `main` changes after 18/12, the teacher runs different code from the graded one; if the repo is private, the clone fails.
  3. **Never tested:** no notebook has been run from scratch by someone who did not write it (roadmap task 5.4).
- **Options:**
  1. ★ **Tag the submitted version and document a "Reproduce from scratch" path.** Tag the submitted commit `v1.0-submission`; notebooks clone that tag (`git clone -b v1.0-submission …`); `data/README.md` gets a short section, linked from the Colab guidelines in `README.md`: (a) open `00_download_data.ipynb` in Colab and run it once (subset into your own Drive), (b) open any numbered notebook, `Runtime > T4 GPU`, run all. The repo stays public, or the teacher is added as a collaborator. Then one member who did not write a notebook runs the path end to end (task 5.4).
  2. **Self-contained zip:** the notebooks use the `src/` folder shipped in the zip (uploaded to Drive) instead of cloning. No GitHub dependency, but one more manual step for the teacher and more code to change.
  3. **No reproduction path:** the saved notebook outputs are the evidence. Least work, but the teacher cannot check any number.
- **Assumptions:** the teacher runs on Colab with a Google account and ~5 GB of free Drive space (4.7 GB subset zip). The time `00_download_data.ipynb` takes has not been measured. Whether the assignment requires the code to run is not stated: it asks for "source code" and a dataset link.
- **Source:** assignment (delivery rules); `data/README.md` ("no need to run 00_download_data again", true for the group, not for the teacher); `src/config.py` (`_find_drive_dir` fallback); roadmap tasks 5.4 and 5.7.
- **Decided by:** proposed by R2 (02/12) for R4/R5.
- **Changed on 02/12 (R2):** option 1 first put the "Reproduce from scratch" section in the root `README.md`; it now goes in `data/README.md`, which already explains the data download and "no need to run 00 again". The root README only links to it. Cost: one more click for the teacher.
- **Status:** open (roadmap vote).

### Figure style: NOVA IMS colours with IBCS notation
- **Decision:** every chart uses one shared style, `src/plots.py` (`use_style()`): the colours of the official NOVA IMS slide template and the IBCS notation rules that apply to ML charts. Data in black/greys; one NOVA accent (blue `#3777FF`) only for the message (best validation epoch, sister-species cells, our 20 species); the reference series (train) light grey, the one that matters (validation) dark; direct labels instead of legends; data labels instead of an x axis on bar charts; no gridlines or top/right frame; horizontal bars for categories, lines for epochs; the title says what is shown; Arial (Liberation Sans on Colab, same metrics).
- **Alternatives:** matplotlib defaults (rainbow `viridis` confusion matrix, blue/orange series, legends), rejected because colour carried no meaning and the figures were not consistent across notebooks; the full NOVA palette as series colours (green, blue, magenta, yellow, red), rejected because IBCS keeps colour for highlights, NOVA yellow `#F6DA00` is unreadable on white, and NOVA green `#0EE071` has little contrast on white.
- **Why:** the report has 5 pages, so every figure must make its point at a glance (grading point 4, report quality). The highlight is chosen per chart to match the project's message: in the confusion matrix, the sister-species cells (label `i` vs `i ^ 1`, D1.5), which are the error type the project measures.
- **Assumptions:** (1) the "NOVA" colour scheme of `TemplateNOVAIMS_2526_v2.pptx` (OneDrive `NOVA IMS - PG_EDSA/`, `theme1.xml`: green `#0EE071`, blue `#3777FF`, magenta `#FF009C`, yellow `#F6DA00`, red `#FF4011`, black, white) is the school's official palette; the web search found no public brand guide to confirm it. (2) IBCS is applied as we read it (SUCCESS rules: say, unify, condense, check, express, simplify, structure), not certified; it is **not** class material [Inferred]. (3) IBCS variance colours (green good, red bad) map to NOVA green/red; no chart uses them yet.
- **Source:** NOVA IMS template (above); IBCS Standards (ibcs.com), external to the course.
- **In the code:** `src/plots.py`; `src/evaluate.py` (`plot_history`, `plot_confusion`, so `3.1` and `3.2` get the style without editing them); chart cells of `01_exploration` (images per species, image sizes) and `01a_metadata_exploration` (photos per species, photos per organ). **Not edited** (one notebook per person, README): `02_baseline_cnn` (phase 2 record, its figures come from a finished GPU run), `training_template` (its curves cell should call `src.evaluate.plot_history` when D3.7 is voted). Saved outputs of `01`/`01a` keep the old look until the notebooks are re-run.
- **Decided by:** proposed 05/12 (with Claude); to confirm with the group.
- **Status:** open (proposal, 05/12).

---

## Report kit (for R5)

Everything the report needs, in one place. The report has 5 pages (Arial 11), annexes are not read, and every number must come from a logged run or a notebook output.

### Where each part of the report comes from

| Report point (assignment) | Decisions | Numbers and figures | State on 02/12 |
|---|---|---|---|
| **Task definition** | D1.1, D1.2, D1.5 | `report/01_task_definition.md`; species table in `README.md` | Draft ready |
| **Evaluation measures** | D1.4, D1.5 "Evaluation", "Data leakage" | Common-sense baseline 5% / 25%; test 111-766 photos per species; 10.6% same-photographer test photos | Closed; write it |
| **Approach** | D2.1-D2.6, D3.1, D3.2, D3.6-D3.9 | Phase 2 table ("Validation results"); 3.1 and 3.2 runs (pending); params and ms per image | Phase 2 done; phase 3 pending |
| **Error analysis** | D1.5 "Backgrounds", phase 4 (R3) | Overfit/underfit runs (`results/figures/class_cnn*`); sister-species errors 32.6% (`baseline_cnn`) vs 26.0% (`class_cnn`) vs 5.3% by chance; flower 81% / leaf 54%; worst species; final test numbers (3.6, 4.7) | Phase 2 evidence ready; test pending |

### Assumptions to state in the report

| # | Assumption | Why it matters | Source |
|---|---|---|---|
| A1 | Validation numbers only chose the model; the final result is the test set, measured once | Validation scores are optimistic (MLF sl. 5-7) | "Data leakage"; MLF sl. 5-6 |
| A2 | Train accuracy in the curves is measured with augmentation and dropout active | Explains why train can sit close to or below validation | `src/evaluate.py`, `plot_history` |
| A3 | Inference time = one `model.predict` over validation, batch 32, Colab T4, including warm-up, divided by the number of images; same method for every run | Comparable across runs, not an absolute phone latency | `src/evaluate.py`; D1.4 |
| A4 | Photos are resized to a square without keeping the 3:4 ratio | Slight distortion, the same in every split | Defense question 24 |
| A5 | 10.6% of test photos come from photographers seen in training: report the full test set and the new-photographers-only test set | Partial leakage | D1.5 "Evaluation"; task 4.7 |
| A6 | The Pl@ntNet-300K paper uses 1,000 classes; we use 20 | Its numbers are context, not a comparison | D1.3 |
| A7 | One seed (42) per configuration; run-to-run noise not measured yet (the 3.1 `reference` re-run is the first estimate) | Small differences between runs may be noise | D3.7, D3.8 |
| A8 | The species, organs and 1,000-photo cap are fixed by a rule, not by results | Answers "did you pick easy species?" | D1.5 |
| A9 | The organ label is never a model input; it is only used to analyse errors | Avoids a shortcut (*T. zebrina* is 95% leaves) | `01_exploration` (organ counts) |
| A10 | MobileNetV2 and batch normalization were not covered in class | They need a justification if used (07/12: D0.5 proposes not using them) | D3.2, D3.8, D0.5 |
| A11 | Feature extraction runs at 224 px, the scratch reference at 180 px unless D3.6 decides otherwise | The resolution difference must be stated if it stays | D3.6 |

### Not final yet: do not present as decided
D3.1, D3.2, D3.6, D3.7 (roadmap votes); D3.8, D3.9 (close with the runs); D5.4. All phase 3 results are pending.
- **06/12:** also open: D3.3, D3.4, D3.10, D3.11, D3.12, D3.13 and D4.3 (proposals, roadmap votes). Phase 3 results so far: only the 3.1 `reference` run (D3.8).
- **07/12:** phase 3 results so far: 3.1 `reference` (0.662, D3.8) and 3.2 VGG16 (0.636, D3.9, with the D3.14 caveats). Also open: D3.14.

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
| 31 | Why are your charts grey with one blue mark? | IBCS notation: grey for data, colour only for the message (e.g. sister-species errors), in the NOVA IMS palette. | "Figure style"; `src/plots.py` |
| 32 | Why feature extraction before fine-tuning? | The new head starts random; its large errors would wreck the pretrained weights. Train the head first, then unfreeze only the top block at a low rate. | D3.10; CNN sl. 111–113 |
| 33 | How do you know you looked at the test set only once? | One function reads it, writes a marker on Drive and refuses a second run; the model was chosen on validation first. | D3.11; D3.13 |
| 34 | Two models are 0.01 apart: why not take the best? | Repeating a run moved macro-F1 by up to 0.025, so 0.01 is noise; within 0.03 we take the cheaper model. | D3.13; D3.8 |
| 35 | Is your latency a phone latency? | No: batch-1 time on one Colab GPU, all models on the same machine. It is a relative cost. | D3.12; A3 |
| 36 | Why is a pretrained VGG16 not better than your small CNN? | With a frozen base it only reuses ImageNet features; they separate species by colour and shape but not the fine detail of our look-alike pairs, and its 6.4 M-weight head overfits. −0.026 is within noise, at 17× the parameters. Fine-tuning tests the next step. | D3.9 (07/12 result); CNN sl. 111–113 |
| 37 | Validation loss went up but accuracy did not drop. How? | The loss also punishes confident mistakes; the model became more confident on the photos it gets wrong while getting the same share right. That is why we stop on loss, not accuracy. | D3.9 (07/12 result); `3.2` curves |
| 38 | Your VGG16 run was interrupted. Can you trust it? | Partly: the resume kept weights and learning rate, but the callbacks restarted; we state it, and every resumed epoch is below the reference anyway. | D3.14 |
| 39 | Why didn't you just use the CNN from class? | We tested it: same pipeline, then one change at a time towards ours (depth, input size, Dense(512), learning-rate schedule, augmentation). The table shows which change moved macro-F1 beyond the 0.03 noise level (fill in after the runs). *08/12, partial:* the class CNN trained exactly as taught, with our light augmentation, reached 0.596 macro-F1 against 0.662 for ours, so ours is better by more than the noise level, with 2.8× fewer parameters (1.23 M vs 3.46 M). Augmentation strength alone changes nothing beyond noise (0.579–0.604 vs 0.596); the other four changes are still being measured. *08/12, after `lr1e3`:* our training schedule (1e-3, halved on plateaus) alone lifts the class CNN from 0.596 to 0.630, just beyond noise, in half the training time; it explains about half of the gap, and the rest must come from the architecture and input size. *08/12, after `no_dense`:* dropping the Dense(512) layer leaves macro-F1 unchanged (0.590 vs 0.596, noise) with 9.5× fewer parameters, so that change is about efficiency, not accuracy; the remaining gap must come from depth or input size. *12/12 wording:* "augmentation strength" here means the class's 20% shifts; the rotation is about the same in both (±40° vs ±36°). | D3.15; `3.1b` notebook |
| 40 | Why mixed precision, and does it change your results? | It only speeds up training on the T4 (16-bit arithmetic); it does not make the model more accurate. Every model we compare was trained the same way, so the comparison stays fair; the ablation, all in float32, is compared only within itself. (Fill in the measured speed-up.) | D3.7 (12/12) |
