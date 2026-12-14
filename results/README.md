# Results and figures

[Project home](../README.md) · [Notebook index](../notebooks/README.md) · [Report guide](../report/README.md)

## Final test

The selected **fine-tuned MobileNetV2** achieved **0.7381 macro-F1**, **77.77% top-1 accuracy** and **97.03% top-5 accuracy** on 7,250 test photos. See the [saved evaluation](../notebooks/3.6_final_evaluation_r3.ipynb) for the breakdown by species and organ.

The 6,484-photo subset in that output excludes photographer–species combinations seen in training. A photographer may still appear in training for another species. See [the subset definition](../src/data.py).

[View the full test confusion matrix](figures/4_test_confusion_matrix.png)

## Validation

| Model | Macro-F1 | Top-5 accuracy |
|---|---:|---:|
| [Scratch CNN](../notebooks/3.1a_own_model_r2.ipynb) | 0.6655 | 94.59% |
| [Frozen VGG16, dense head](../notebooks/3.2a_fe_vgg16_r2.ipynb) | 0.5853 | 89.96% |
| [Frozen VGG16, pooled head](../notebooks/3.2b_fe_vgg16_gap_r2.ipynb) | 0.6249 | 91.59% |
| [Frozen MobileNetV2](../notebooks/3.2c_fe_mobilenetv2_r2.ipynb) | 0.6644 | 94.09% |
| [Fine-tuned VGG16](../notebooks/3.3a_ft_vgg16_r3.ipynb) | 0.7381 | 95.66% |
| [Fine-tuned MobileNetV2](../notebooks/3.3b_ft_mobilenetv2_r2.ipynb) | 0.7370 | 97.13% |

The [paired bootstrap](../notebooks/3.4_bootstrap_val_r2.ipynb) gave a 95% interval of −0.011 to +0.013 for the validation macro-F1 difference between fine-tuned VGG16 and MobileNetV2, grouping photos by photographer. The [T4 benchmark](../notebooks/3.5_efficiency_r4.ipynb) shows the trade-off. VGG16 processed one image faster, while MobileNetV2 used fewer parameters and less time per image in batches of 32.

## Figure guide

| Evidence | Files | Source |
|---|---|---|
| Classroom CNN without regularisation | [Accuracy](figures/class_cnn_noreg_accuracy.png) · [Loss](figures/class_cnn_noreg_loss.png) | [Baselines](../notebooks/2_baseline_cnn.ipynb) |
| MobileNetV2 fine-tuning | [Training and validation curves](figures/3.3_ft_mobilenetv2_curves.png) | [Training run](../notebooks/3.3b_ft_mobilenetv2_r2.ipynb) |
| Backgrounds and visual errors | [Flowers](figures/4_gradcam_sanity_flowers.png) · [Backgrounds](figures/4_gradcam_backgrounds.png) · [Same-genus errors](figures/4_gradcam_sister_errors.png) | [Grad-CAM](../notebooks/4_gradcam_r2.ipynb) |
| Background audit | [Training sample](tables/background_check.csv) | [Image exploration](../notebooks/1_exploration.ipynb) |

![Grad-CAM examples on validation images](figures/4_gradcam_report_strip.png)

[All figures](figures/) · [Saved tables](tables/) · [Error analysis](../report/04_error_analysis.md)
