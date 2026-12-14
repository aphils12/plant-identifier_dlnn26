# Experimental notebooks

[Project home](../README.md) · [Decision log](../DECISIONS.md#contents) · [Results](../results/README.md) · [Report](../report/README.md)

## Reading order

The links follow the analysis. For a quick review, start with [model selection and test results](3.6_final_evaluation_r3.ipynb) and [Grad-CAM](4_gradcam_r2.ipynb). See [execution dependencies](#execution-dependencies) before running any cells.

| Notebook | Question or task | Decision |
|---|---|---|
| [0 · Download](0_download_data.ipynb) | Retrieve the selected photographs from Zenodo. | [D1.3](../DECISIONS.md#d1-3) |
| [1 · Images](1_exploration.ipynb) | Inspect image sizes, organs and backgrounds. | [D1.5](../DECISIONS.md#d1-5) |
| [1a · Metadata](1a_metadata_exploration.ipynb) | Trace the selection of ten pairs of species from the full dataset. | [D1.5](../DECISIONS.md#d1-5) |
| [2 · Baselines](2_baseline_cnn.ipynb) | Compare classroom CNNs with the scratch reference. | [D2.3](../DECISIONS.md#d2-3) |
| [3.1a · Regularisation](3.1a_own_model_r2.ipynb) | Compare the 224 px reference with two L2 penalties. | [D3.8](../DECISIONS.md#d3-8) |
| [3.1b · Ablation](3.1b_class_vs_own_ablation_r2.ipynb) | Start with the classroom CNN and vary one setting at a time (R2). | [D3.15](../DECISIONS.md#d3-15) |
| [3.1b · Depth and resolution](3.1b_ablation_depth5_px180_r1.ipynb) | Read the two additional runs (R1) alongside the [ablation table](../report/04a_ablation.md). | [D3.15](../DECISIONS.md#d3-15) |
| [3.2a · VGG16](3.2a_fe_vgg16_r2.ipynb) | Train a dense classifier on frozen VGG16 features. | [D3.9](../DECISIONS.md#d3-9) |
| [3.2b · VGG16 with GAP](3.2b_fe_vgg16_gap_r2.ipynb) | Replace the dense head with global average pooling (GAP). | [D3.9](../DECISIONS.md#d3-9) |
| [3.2c · MobileNetV2](3.2c_fe_mobilenetv2_r2.ipynb) | Use the same type of pooling head on a different backbone. | [D3.9](../DECISIONS.md#d3-9) |
| [3.3a · Tune VGG16](3.3a_ft_vgg16_r3.ipynb) | Unfreeze block 5 of the dense-head VGG16 model. | [D3.10](../DECISIONS.md#d3-10) |
| [3.3b · Tune MobileNetV2](3.3b_ft_mobilenetv2_r2.ipynb) | Adapt the top block while keeping batch normalisation frozen. | [D3.10](../DECISIONS.md#d3-10) |
| [3.4 · Bootstrap](3.4_bootstrap_val_r2.ipynb) | Estimate validation uncertainty by photo and by photographer. | [D3.13](../DECISIONS.md#d3-13) |
| [3.5 · Efficiency](3.5_efficiency_r4.ipynb) | Compare model sizes and inference speed on a T4. | [D3.12](../DECISIONS.md#d3-12) |
| [3.6 · Final evaluation](3.6_final_evaluation_r3.ipynb) | Inspect the saved model selection and test results. | [D3.11](../DECISIONS.md#d3-11) |
| [4 · Grad-CAM](4_gradcam_r2.ipynb) | Examine validation examples and the distribution of heatmap activation. | [D4.3](../DECISIONS.md#d4-3) |

## Execution dependencies

- **Data.** Follow the [data guide](../data/README.md). If the selected archive is already available, skip the download. The metadata study explains how the subset was chosen.
- **Training.** Run each experiment in its own Colab session with a distinct run name. The two 3.1b notebooks cover different variants. The early ablation uses float32, while the main comparison uses 224 px inputs and mixed precision.
- **Fine-tuning.** Notebook 3.3a loads the VGG16 checkpoint from 3.2a. Notebook 3.3b loads the MobileNetV2 checkpoint from 3.2c. The pooled VGG16 run in 3.2b is a separate comparison.
- **Comparison.** The bootstrap and timing notebooks need saved candidate models. The selection table uses the experiment log and efficiency measurements. See the [Drive setup](../README.md#work-environment).
- **Final evaluation.** Use the saved 3.6 outputs for review. The test set has already been evaluated. Notebook 4 uses validation images for Grad-CAM and reads the saved test confusion matrix for the report.
