# Class-Balanced Aerial Segmentation

**Two-Stage DeepLabv3+ Training for Minority Land-Cover Classes**

A pipeline for semantic segmentation of high-resolution aerial imagery that keeps the rare classes (bare land, street tree, parking lot) from being drowned out by the common ones (road, building, forest). Built on DeepLabv3+ with a ResNet-50 backbone, trained in two stages with composition-aware losses.

## Why two stages

Aerial land-cover datasets are heavily skewed. Train a single model on the full distribution with a vanilla loss and the result is predictable: roads, buildings, and forest get sharp boundaries, while bare land and street tree barely register in the IoU. Reweighting losses on the full set helps a bit but compromises majority performance. Subsampling minority tiles in isolation overfits to those tiles.

The two-stage scheme splits the problem:

1. Train on the full set with a Dice plus Focal loss to get an honest segmentation baseline across all classes.
2. Retrain on a minority-oversampled subset with a composite loss that adds class-weighted cross-entropy on top, lifting the rare classes without hurting the common ones.

Headline results on the AI Hub aerial dataset:

| Metric | Stage 1 | Stage 2 |
|---|---|---|
| Pixel accuracy | 0.9014 | **0.9490** |
| Mean IoU | 0.7409 | **0.8619** |
| Bare land IoU (the rarest class) | 0.4359 | **0.8348** |
| Street tree IoU | 0.5163 | **0.6562** |

Bare land nearly doubles. Street tree gains 14 IoU points. Majority classes hold or improve.

## Method

![Two-stage training pipeline and DeepLabv3+ architecture](docs/architecture.png)

The left panel shows the training pipeline (pre-training, then minority-focused fine-tuning with a composite loss). The right panel shows the DeepLabv3+ backbone used in both stages: a ResNet-50 encoder feeding an Atrous Spatial Pyramid Pooling module with parallel dilated convolutions at rates 6, 12, and 18 plus a global pooling branch, followed by a lightweight decoder that fuses the ASPP output with low-level features and upsamples back to the input resolution.

### Stage 1: Baseline training

Trained on the full AI Hub dataset with a combined Dice plus Focal loss:

```
L = L_Dice + L_Focal
```

Dice covers pixel-wise overlap, Focal down-weights easy pixels so the optimiser keeps paying attention to hard regions. This gives a stable starting point across all ten classes without any explicit minority handling.

### Stage 2: Minority-focused retraining

The Stage 1 checkpoint is loaded and retrained on a curated subset, built by oversampling tiles that contain a high fraction of minority pixels. The loss becomes:

```
L = α · L_WCE + β · L_Dice + γ · L_Focal
```

with `α = 1.0`, `β = 1.8`, `γ = 1.5`.

Adding class-weighted cross-entropy is the part that does the lifting. Dice and Focal stay in to keep boundaries sharp and avoid the common WCE failure mode of producing noisy minority predictions.

## Dataset

AI Hub aerial imagery dataset ([link](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=641)). 512 x 512 tiles, pixel-level annotation, ten classes:

`Background, Building, Parking lot, Road, Street tree, Farmland, Greenhouse, Forest, Bare land, Water body`

Augmentation during training: random horizontal flip. The minority subset for Stage 2 is built by ranking tiles by minority-pixel density and oversampling the top portion.

A second held-out dataset is used purely for cross-dataset evaluation. It is never seen during training in either stage.

## Training setup

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Optimiser | Adam |
| Learning rate | 8e-5 |
| Batch size | 32 |
| Input size | 512 x 512 |
| Backbone init | ImageNet pretrained ResNet-50 |
| Stages | 2 (same lr and batch size across both) |

## Results

### Per-class IoU on AI Hub test set

| Class | Stage 1 IoU | Stage 2 IoU | Delta |
|---|---|---|---|
| Background | 0.8190 | 0.8942 | +0.0752 |
| Building | 0.7867 | 0.8856 | +0.0989 |
| Parking lot | 0.7533 | 0.8176 | +0.0643 |
| Road | 0.8666 | 0.9189 | +0.0523 |
| Street tree | 0.5163 | 0.6562 | +0.1399 |
| Farmland | 0.8642 | 0.9309 | +0.0667 |
| Greenhouse | 0.7929 | 0.9173 | +0.1244 |
| Forest | 0.7742 | 0.8618 | +0.0876 |
| Bare land | 0.4359 | 0.8348 | **+0.3989** |
| Water body | 0.8002 | 0.9017 | +0.1015 |
| **Mean** | **0.7409** | **0.8619** | **+0.1210** |

Every single class improves. The biggest gains land on the classes that were starved during Stage 1, which is the point.

### Cross-dataset evaluation

Same model, evaluated on the held-out external dataset that was never used for training. Improvements carry across all classes, indicating the Stage 2 retraining is genuinely learning class structure rather than memorising tile statistics from the AI Hub training distribution.

### Qualitative results

![Qualitative segmentation results, input and predicted mask](docs/qualitative_results.png)

Two scenes from Korea. Top row is a dense residential block where buildings (red) are tightly packed alongside small green patches (street tree). Bottom row is a riverside scene with bare land (brown), water body (cyan), road (grey), and assorted small structures. The Stage 2 predictions track the ground truth closely on the rare classes that Stage 1 typically misses or smears.

## Repository structure

```
aerial-seg-2stage/
├── data/                    # dataset roots (gitignored)
├── network/
│   ├── __init__.py
│   └── _deeplab_.py
├── inference.py
├── utils.py
├── docs/                    # README figures
└── README.md
```

