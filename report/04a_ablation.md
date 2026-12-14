# 4.x Why our CNN differs from the class network

*Draft by R1 for section 4 (results and error analysis). Validation set, float32, one run per row; sources: DECISIONS D3.15, `experiments.csv`.*

Our from-scratch reference, `baseline_cnn` (macro-F1 0.662), differs from the CNN taught in class in five ways. To see which differences matter, we started from the class network with our light augmentation and changed one thing at a time.

| Change from the class network | Macro-F1 | Δ | Parameters |
|---|---|---|---|
| None (class network, light augmentation) | 0.596 | | 3.46 M |
| (a) Five convolutional layers instead of four | 0.605 | +0.009 | 4.27 M |
| (b) 180 px input instead of 150 px | 0.593 | −0.003 | 5.56 M |
| (c) No Dense(512) layer | 0.590 | −0.006 | 0.37 M |
| (d) Learning rate 1e-3, halved on plateau, instead of 1e-4 | 0.630 | +0.034 | 3.46 M |
| (e) Class augmentation (adds 20% shifts) | 0.579 (repeat 0.604) | −0.017 (+0.008) | 3.46 M |
| (a) to (d) together: `baseline_cnn` | 0.662 | +0.067 | 1.23 M |

Only the learning-rate schedule (d) moves macro-F1 by more than our 0.03 noise level, and only just. Depth, input size and the dense layer change nothing on their own. Removing the dense layer keeps the same score with 9.5 times fewer weights, and 180 px adds 61% more weights and 26% more time per image for no gain. The remaining 0.032 between (d) and `baseline_cnn` is therefore not due to any single change: it appears only when the changes are combined, which a one-at-a-time design cannot separate. No change helped with leaves: leaf accuracy stayed between 0.47 and 0.53, against 0.72 to 0.78 for flowers.
