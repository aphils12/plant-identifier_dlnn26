# 3. Modelling approach and efficiency trade-off

We built models step by step—from scratch convolutional networks to pretrained transfer learning and selective fine-tuning—keeping each comparison inside one precision and image-size setup.

## Scratch baselines and controlled ablation (float32)

Initial scratch models were trained in `float32` with RMSprop. Without regularisation, a four-block classroom CNN (150 px) overfitted badly: 95% training versus 54% validation accuracy (**0.486** macro-F1; **Figure 1**). Adding strong augmentation and `Dropout(0.5)` at a fixed learning rate of `1e-4` swung to underfitting (63% train / 63% validation, **0.579** macro-F1; **0.604** on repeat). By contrast, our five-block reference CNN (180 px, 1.23 M parameters, light augmentation, no hidden dense layer, learning rate `1e-3` with plateau decay) reached **0.662** validation macro-F1 (0.662 on exact repeat)—71% top-1 accuracy, over 13× better than random guessing.

To find out what drove that gain, we changed one setting at a time on the classroom CNN with light augmentation (**0.596** macro-F1, **3.46 M** parameters; full table in Section 4). Only raising the starting learning rate to `1e-3` with plateau decay exceeded our 0.03 margin (**0.630**, +0.034, in 31 vs. 74 epochs). Adding a fifth convolution (**0.605**), raising input size to 180 px (**0.593**, +61% weights and +26% time for no gain), or removing `Dense(512)` (**0.590**, cutting parameters **9.5×** to 0.37 M) were all within noise on their own, showing that the remaining +0.032 gap to the reference CNN comes from combining changes.

## Unified comparison at 224×224 (mixed precision)

To compare scratch and pretrained networks fairly on the same inputs, every candidate model was trained at **224×224** using `mixed_float16` on a Colab Tesla T4 (seed 42, RMSprop, light augmentation, `Dropout(0.5)`, early stopping patience 10). Mixed precision speeds up T4 arithmetic while keeping `float32` master weights and softmax outputs; our reference CNN scored identically under both setups (**0.662** float32/180 px vs. **0.666** mixed_float16/224 px).

| Model (224 px, mixed precision) | Params (Trainable) | File (MB) | T4 b1 / b32 (ms) | Val Macro-F1 (95% CI) | Val Top-5 | Sister Share |
|---|---:|---:|---:|---:|---:|---:|
| Scratch reference CNN | 1.49 M (1.49 M) | 17.96 | **2.09** / **0.20** | 0.666 (0.654–0.677) | 0.946 | 34.6% |
| Scratch CNN + L2 (`1e-4`) | 1.49 M (1.49 M) | 17.96 | 1.76 / 0.21 | 0.612 (0.600–0.624) | 0.934 | 27.9% |
| Frozen VGG16 + Flatten (`Dense 256`) | 21.14 M (6.43 M) | 136.11 | 3.91 / 1.42 | 0.585 (0.572–0.597) | 0.900 | 33.4% |
| Frozen VGG16 + GAP | 14.72 M (10.3 k) | 59.09 | 5.32 / 1.42 | 0.625 (0.613–0.637) | 0.916 | 30.3% |
| Frozen MobileNetV2 + GAP | 2.28 M (25.6 k) | **9.95** | 7.77 / 1.33 | 0.664 (0.651–0.676) | 0.941 | 35.0% |
| Fine-tuned VGG16 (block 5) | 21.14 M (13.51 M) | 192.75 | 4.84 / 1.46 | **0.738** (0.726–0.748) | 0.957 | 43.9% |
| **Fine-tuned MobileNetV2 (top block)** | **2.28 M (0.90 M)** | **16.98** | 7.75 / **1.31** | **0.737** (0.726–0.747) | **0.971** | 44.8% |

*Table 1. Controlled validation results (7,243 photos) and single-session T4 efficiency benchmark (batch-1 median ms / batch-32 ms per image).*

Four clear lessons guided our final choice:
1. **L2 weight decay hurt the scratch reference:** both `L2=1e-3` (**0.608**) and `L2=1e-4` (**0.612**) caused underfitting (−0.058 and −0.053 vs. reference). Light augmentation and `Dropout(0.5)` were already enough.
2. **Head design mattered as much as the backbone:** on frozen VGG16, the classroom `Flatten → Dense(256)` head has 6.43 M trainable weights—over 4× our entire scratch CNN—and overfitted quickly (**0.585**). Switching to Global Average Pooling (GAP, 10.3 k trainable weights) added **+0.040** macro-F1 (**0.625**) and more than halved file size. Frozen MobileNetV2 + GAP matched the scratch reference (**0.664** vs. **0.666**; CI −0.013 to +0.015), beating it on leaves (0.604 vs. 0.559) while trailing on flowers (0.774 vs. 0.816).
3. **Top-block fine-tuning unlocked transfer learning:** unfreezing the last convolutional block at learning rate `1e-5` (keeping BatchNormalization layers frozen in MobileNetV2) boosted VGG16 by **+0.153** (to **0.738**) and MobileNetV2 by **+0.073** (to **0.737**)—both **+0.071** above the scratch reference (100% of bootstrap draws > 0). MobileNetV2 also trained smoothly (**Figure 1**, validation loss falling steadily from 0.91 to 0.68 without VGG16's 1.02–1.37 spikes; note that training accuracy is measured with augmentation and dropout active, so it sits close to validation).
4. **Accuracy vs. efficiency choice:** MobileNetV2 uses lightweight depthwise separable convolutions to match ImageNet-grade features at a fraction of VGG16's size. Paired bootstrap confirmed a statistical tie between fine-tuned VGG16 and MobileNetV2 (**+0.0012**, 95% CI **−0.011 to +0.013**; photographer-clustered SE = 0.006). Under our tie-breaker rule, we selected **fine-tuned MobileNetV2** before touching the test set: **11.4× smaller file** (16.98 vs. 192.75 MB), **9.3× fewer parameters** (2.28 M vs. 21.14 M), higher top-5 (**0.971** vs. 0.957), and faster batch-32 throughput (1.31 vs. 1.46 ms/img). Its slower batch-1 T4 time (7.75 vs. 4.84 ms) reflects GPU kernel-launch overhead across many small layers rather than heavy compute. An exploratory average of both fine-tuned models reached **0.769** on validation (+0.031), showing complementary errors—left as future work to keep deployment simple.

*[Insert Figure 1: Training vs. validation curves — unregularised 4-block CNN overfitting vs. smooth convergence of fine-tuned MobileNetV2.]*
