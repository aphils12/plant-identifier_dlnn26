# 4. Generalisation, error analysis and conclusions

## Final test evaluation and leakage check

Table 2 reports the single, locked test evaluation of our chosen **fine-tuned MobileNetV2** alongside its validation baseline and the unseen-photographer test subset.

| Split | Photos | Macro-F1 | Top-1 Acc. | Top-5 Acc. | Sister Error Share | Flower / Leaf Acc. |
|---|---:|---:|---:|---:|---:|---:|
| Validation (selection) | 7,243 | 0.7370 | 0.7777 | 0.9713 | 44.8% | 0.831 / 0.684 |
| **Test — all photos (final)** | **7,250** | **0.7381** | **0.7777** | **0.9703** | **41.3%** | **0.835 / 0.679** |
| Test — new photographers | 6,484 | 0.7332 | 0.7776 | 0.9690 | 40.4% | 0.835 / 0.679 |

*Table 2. Locked one-shot test evaluation compared with validation and the unseen-photographer subset.*

The model generalises with **zero overfitting to validation**: test macro-F1 (**0.7381**) and top-1 accuracy (**77.8%**) match validation to within 0.001, beating random guessing by **15.6×** on top-1 and placing the true species inside the top five in **97.0%** of unseen photographs. Excluding the 766 photographs from seen photographers moves macro-F1 by only **−0.0049** (and top-1 by −0.0001), proving that the 10.6% partial photographer overlap did not inflate results. For broad context only—not a direct comparison, as the full benchmark covers 1,000 long-tailed species rather than 20 well-sampled ones—Garcin et al. (2021) reported 81.4% top-1 and 94.3% top-5 with ResNet-50 on full Pl@ntNet-300K.

## Error analysis: sister species, organs and backgrounds

Three clear patterns explain where the final model still makes mistakes:

1. **Fine-tuning removes easy errors, not close look-alikes.** On validation, fine-tuning cut total errors from ~2,079 to 1,610, but same-genus mistakes barely fell (~728 → ~720) while cross-genus errors dropped sharply (~1,351 → ~890). On the test set (**Figure 2**), **41.3%** of all errors remain between sister species—**7.8×** the 5.3% chance rate. The five weakest test species belong to the exact same three genera seen on validation: *Calendula arvensis* (**0.402**; unseen photographers 0.367), *Petrosedum rupestre* (**0.492**), *Cucurbita maxima* (**0.497**), *Cucurbita pepo* (**0.562**) and *Petrosedum sediforme* (**0.641**). Visually, small *Calendula* blooms overlap across species, *Cucurbita* foliage and squash fruits look nearly identical, and fine succulent leaf-tip cues in *Petrosedum* are partly lost at 224 px.
2. **Leaves stay much harder than flowers.** On test, flower photographs reach **83.5%** accuracy (`n = 4,643`) versus **67.9%** for leaves (`n = 2,350`)—a **15.6-point gap** (15.7 points for unseen photographers). Fruit scores **68.1%** (`n = 144`), whole-plant habit **63.6%** (`n = 77`), and bark **55.6%** (`n = 36`, too small for firm conclusions). Flowers provide stronger colour and shape cues than foliage alone.
3. **Grad-CAM shows plant focus, not background shortcuts.** To test whether the model relied on cluttered backgrounds, we inspected Grad-CAM heatmaps from MobileNetV2's final post-ReLU convolutional layer on validation images (**Figure 3**), using centred pre-softmax logits so high-confidence predictions do not saturate. Across 60 stratified validation images, activation on the outer image border averaged **11.8%** for correct predictions (`n = 30`), **11.5%** for sister errors (`n = 15`), and **13.8%** for cross-genus errors (`n = 15`)—more than four times lower than the **49.0%** uniform baseline. Visual panels confirm tight focus on petals (border 16–32%), indoor *Tradescantia* leaves (border **11–18%**, ignoring the wooden table and pot), and *Cucurbita* fruits (border **1–9%**, ignoring soil and stone tiles). In all six high-confidence sister errors, both the predicted (border **2–31%**) and true-class (border **2–32%**) heatmaps sit on the exact same plant organ—for example, focusing on *Petrosedum* leaves while ignoring the blue ceramic pot and marble table—showing genuine visual similarity rather than background shortcuts.

*[Insert Figure 2: Test confusion matrix of fine-tuned MobileNetV2 with same-genus sister pairs outlined in blue.]*  
*[Insert Figure 3: Validation Grad-CAM strip — Papaver flower, Tradescantia indoor leaf, Cucurbita fruit, and Petrosedum sister error in a ceramic pot.]*

## Limitations and take-away

Our scope carries three clear limits: the classifier cannot reject species outside the 20 classes, resizing 3:4 photos to 224×224 squares introduces slight distortion, and each setup ran with one seed (mitigated by paired bootstrap). Future work with the highest payoff would test aspect-preserving higher-resolution crops, combine multiple organ photos from one plant observation, or add an open-set rejection threshold.

**Take-away:** Selective top-block fine-tuning is the main driver of performance—gaining **+0.071 macro-F1** on validation over a tuned scratch CNN—and a compact **MobileNetV2 (2.28 M parameters, 17 MB)** matches a **9.3× larger VGG16** while reaching **0.7381 macro-F1** (**0.7332** on unseen photographers) and **97.0% top-5 accuracy** on the locked test set. Because remaining errors come mainly from same-genus look-alikes (**41.3%**) and leaf-only photos rather than background shortcuts, showing users a top-5 shortlist is far more reliable in the field than a single forced label.

---
**References, data & disclosure:** Garcin, C., Joly, A., Bonnet, P., Affouard, A., Lombardo, J.-C., Chouet, M., Servajean, M., Lorieul, T., & Salmon, J. (2021). *Pl@ntNet-300K: a plant image dataset with high label ambiguity and a long-tailed distribution.* NeurIPS Datasets & Benchmarks. Dataset v2: `https://zenodo.org/records/10419064` (dataset metadata CC BY 4.0; individual photographs predominantly CC BY-SA 4.0, 305,614/306,087). AI coding and writing assistants supported refactoring, documentation and drafting; Group 4 executed and verified all experiments, decisions and reported results.
