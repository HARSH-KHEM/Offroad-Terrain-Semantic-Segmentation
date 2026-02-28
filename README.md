<div align="center">

# 🏜️ Off-Road Terrain Semantic Segmentation using DINOv2

**Pixel-wise semantic segmentation of desert terrain into 10 classes using a DINOv2 backbone**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

</div>

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Approach & Architecture](#-approach--architecture)
- [Evaluation Metrics](#-evaluation-metrics)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Observations & Insights](#-observations--insights)
- [Future Improvements](#-future-improvements)
- [Authors](#-authors)

---

## 🎯 Problem Statement

Autonomous navigation in off-road desert environments requires robust terrain understanding. Unlike structured urban roads, desert terrains contain irregular surfaces such as rocks, bushes, dry grass, logs, and cluttered landscapes.

The objective of this project is to perform **pixel-wise semantic segmentation** of off-road desert images into **10 terrain classes** to enable intelligent terrain perception.

Each pixel in an image is classified into one of the following classes:

| # | Class | # | Class |
|---|-------|---|-------|
| 1 | Background | 6 | Ground Clutter |
| 2 | Trees | 7 | Logs |
| 3 | Lush Bushes | 8 | Rocks |
| 4 | Dry Grass | 9 | Landscape |
| 5 | Dry Bushes | 10 | Sky |

> This segmentation system can support autonomous vehicles, robotic exploration systems, and off-road mobility platforms.

---

## 🧠 Approach & Architecture

### Backbone — DINOv2 (Self-Supervised Vision Transformer)

We use **DINOv2 (ViT-S/14)** as a frozen feature extractor.

**Why DINOv2?**

| Advantage | Description |
|-----------|-------------|
| Self-supervised pretraining | Trained on large-scale datasets without manual labels |
| Strong representations | General-purpose visual features transfer well |
| Transfer learning | Excellent out-of-the-box feature quality |
| Semantic awareness | Captures high-level semantic structure |

The backbone outputs normalized patch tokens, which serve as input to the segmentation head.

### Segmentation Head — ConvNeXt-Style Decoder

A lightweight ConvNeXt-inspired segmentation head is implemented:

1. **Convolutional stem layer** — initial feature projection
2. **Depthwise convolution block** — spatial feature mixing
3. **Pointwise convolution** — channel-wise feature mixing
4. **1×1 classifier layer** — per-pixel class prediction
5. **Bilinear upsampling** — restore original image resolution

> This design keeps the model efficient while leveraging strong transformer features.

### Loss Function

**Cross-Entropy Loss** is used for multi-class pixel-wise classification.

---

## 📊 Evaluation Metrics

To ensure robust evaluation, multiple metrics are used:

| Metric | Description |
|--------|-------------|
| **Mean IoU (mIoU)** | Primary metric — intersection over union averaged across classes |
| **Dice Score (F1)** | Measures overlap quality between prediction and ground truth |
| **Pixel Accuracy** | Overall percentage of correctly classified pixels |
| **Per-class IoU** | Class-wise performance breakdown |

All metrics are computed for both training and validation splits.

---

## 📈 Results

### Validation Performance

| Metric | Score |
|--------|-------|
| IoU | ~0.34 |
| Dice Score | ~0.46+ |
| Pixel Accuracy | ~0.71 |

### Test Performance (Unseen Desert Images)

| Metric | Score |
|--------|-------|
| Mean IoU | ~0.2186 |

> The drop from validation to test indicates **domain shift**, which is common in real-world terrain segmentation tasks. The model still generalizes reasonably well to unseen desert conditions.

---

## 📁 Project Structure

```
Offroad_Segmentation_Scripts/
│
├── train_segmentation.py       # Training script
├── test_segmentation.py        # Inference & evaluation script
├── segmentation_head.pth       # Trained model weights
├── README.md
│
├── train_stats/
│   ├── training_curves.png
│   ├── iou_curves.png
│   ├── dice_curves.png
│   ├── all_metrics_curves.png
│   └── evaluation_metrics.txt
│
└── predictions/
    ├── masks/                  # Raw predicted masks
    ├── masks_color/            # Colorized masks
    ├── comparisons/            # Side-by-side comparison images
    ├── evaluation_metrics.txt
    └── per_class_metrics.png
```

| Folder | Description |
|--------|-------------|
| `train_stats/` | Training curves, validation metrics — IoU, Dice, Loss, and Accuracy plots |
| `predictions/` | Predicted masks (raw & colorized), comparison images, per-class analysis |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)

### Step 1 — Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
# venv\Scripts\activate    # Windows
```

### Step 2 — Install Dependencies

```bash
pip install torch torchvision matplotlib opencv-python tqdm pillow
```

### Step 3 — Train the Model

```bash
python train_segmentation.py
```

### Step 4 — Run Inference on Test Dataset

```bash
python test_segmentation.py
```

---

## 🔍 Observations & Insights

- Validation performance is significantly higher than test performance, suggesting **domain variation** between training and test terrain.
- Terrain segmentation in desert environments is inherently challenging due to:
  - Similar color textures across classes
  - Irregular and amorphous shapes
  - Lighting and shadow variations
  - Fine-grained boundary ambiguity

---

## 🛠️ Future Improvements

- [ ] Hybrid **Dice + Cross-Entropy** loss function
- [ ] Data augmentation (color jitter, rotation, scaling)
- [ ] Fine-tuning DINOv2 backbone (unfreeze later layers)
- [ ] Multi-scale feature aggregation (FPN / UPerNet)
- [ ] Domain adaptation strategies
- [ ] Class imbalance handling (weighted loss / oversampling)

---

## ✍️ Authors

**Harsh Khem** & **Kartik Ojha**

> 🏆 Hackathon Submission — Off-Road Semantic Segmentation