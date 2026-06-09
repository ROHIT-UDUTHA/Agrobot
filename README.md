# 🌿 AgroBot — Plant Disease Classification System

A deep learning-based plant disease classification system that identifies diseases from leaf images using **EfficientNetB0** transfer learning, with **Grad-CAM** visual explanations and a premium **Streamlit** web application.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Supported Classes](#supported-classes)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Streamlit App](#streamlit-app)
- [Architecture](#architecture)
- [Dataset Note](#dataset-note)

---

## Overview

AgroBot classifies plant leaf images into **16 disease/healthy categories** across 4 plant types (Apple, Corn, Potato, Tomato). The system uses:

- **EfficientNetB0** backbone with ImageNet pretrained weights
- **Two-phase training**: frozen backbone → fine-tuned top layers
- **Grad-CAM** for visual explainability (highlights infected regions)
- **Streamlit** web app with dark theme, glassmorphism design, and disease information

---

## Supported Classes

| # | Class | Plant | Status |
|---|-------|-------|--------|
| 1 | Apple Leaf Healthy | 🍎 Apple | ✅ Healthy |
| 2 | Apple Leaf Rust | 🍎 Apple | 🔴 Diseased |
| 3 | Apple Leaf Scab | 🍎 Apple | 🔴 Diseased |
| 4 | Corn Gray Leaf Spot | 🌽 Corn | 🔴 Diseased |
| 5 | Corn Leaf (Healthy) | 🌽 Corn | ✅ Healthy |
| 6 | Corn Leaf Blight | 🌽 Corn | 🔴 Diseased |
| 7 | Corn Leaf Rust | 🌽 Corn | 🔴 Diseased |
| 8 | Potato Leaf Blight | 🥔 Potato | 🔴 Diseased |
| 9 | Potato Leafroll Virus | 🥔 Potato | 🔴 Diseased |
| 10 | Tomato Leaf Bacterial Spot | 🍅 Tomato | 🔴 Diseased |
| 11 | Tomato Leaf Early Blight | 🍅 Tomato | 🔴 Diseased |
| 12 | Tomato Leaf Healthy | 🍅 Tomato | ✅ Healthy |
| 13 | Tomato Leaf Late Blight | 🍅 Tomato | 🔴 Diseased |
| 14 | Tomato Leaf Mold | 🍅 Tomato | 🔴 Diseased |
| 15 | Tomato Leaf Powdery Mildew | 🍅 Tomato | 🔴 Diseased |
| 16 | Tomato Septoria Leaf Spot | 🍅 Tomato | 🔴 Diseased |

---

## Project Structure

```
Agrobott/
├── train/                     # Training images (16 class folders)
├── test/                      # Test images (16 class folders)
├── models/                    # [Auto-generated after training]
│   ├── best_model.keras       #   Trained model weights
│   ├── class_labels.json      #   Ordered class names
│   └── training_history.json  #   Training metrics per epoch
├── results/                   # [Auto-generated after training]
│   ├── training_curves.png    #   Accuracy & loss plots
│   ├── confusion_matrix.png   #   Confusion matrix heatmap
│   ├── classification_report.txt
│   └── gradcam/               #   Grad-CAM visualizations
├── config.py                  # Centralized configuration
├── train.py                   # Training pipeline (2-phase)
├── evaluate.py                # Standalone test evaluation
├── gradcam.py                 # Grad-CAM implementation
├── predict.py                 # Inference module + CLI
├── app.py                     # Streamlit web application
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## Setup

### Prerequisites

- Python 3.11+
- pip

### Installation

```bash
# Clone or navigate to the project directory
cd Agrobott

# Install dependencies
pip install -r requirements.txt
```

> **GPU Support**: TensorFlow will automatically use CUDA-enabled GPUs if available. For CPU-only systems, training will be slower but functional.

---

## Training

Run the complete two-phase training pipeline:

```bash
python train.py
```

### What happens:

1. **Data Loading** — Loads images from `train/`, splits 80/20 for train/validation
2. **Phase 1 (Feature Extraction)** — Trains classification head with frozen EfficientNetB0 backbone (20 epochs, lr=0.001)
3. **Phase 2 (Fine-Tuning)** — Unfreezes top layers and fine-tunes (15 epochs, lr=0.00001)
4. **Evaluation** — Tests on held-out test set, generates reports
5. **Visualization** — Saves training curves and confusion matrix

### Outputs:

| File | Description |
|------|-------------|
| `models/best_model.keras` | Best model by validation accuracy |
| `models/training_history.json` | Per-epoch metrics (both phases) |
| `models/class_labels.json` | Ordered class name list |
| `results/training_curves.png` | Accuracy & loss curves |
| `results/confusion_matrix.png` | Confusion matrix heatmap |
| `results/classification_report.txt` | Per-class precision/recall/F1 |

### Training Configuration

All hyperparameters are in `config.py`:

| Parameter | Value |
|-----------|-------|
| Image Size | 224×224 |
| Batch Size | 32 |
| Phase 1 Epochs | 20 |
| Phase 1 LR | 0.001 |
| Phase 2 Epochs | 15 |
| Phase 2 LR | 0.00001 |
| Early Stop Patience | 5 |
| Validation Split | 20% |

---

## Evaluation

Run standalone evaluation on the test set (after training):

```bash
python evaluate.py
```

Generates per-class and macro precision, recall, F1-score, plus a confusion matrix.

---

## Inference

### Python API

```python
from predict import predict, predict_with_gradcam

# Basic prediction
result = predict("path/to/leaf.jpg")
print(result)
# {
#     "prediction": "apple leaf rust",
#     "confidence": 96.4,
#     "top_predictions": [
#         {"class": "apple leaf rust", "score": 96.4},
#         {"class": "apple leaf scab", "score": 2.1},
#         {"class": "apple leaf healthy", "score": 1.5}
#     ]
# }

# Prediction with Grad-CAM
result = predict_with_gradcam("path/to/leaf.jpg")
# Same dict + "gradcam_overlay" key (numpy array)
```

### CLI

```bash
# Basic prediction
python predict.py --image path/to/leaf.jpg

# With Grad-CAM visualization saved
python predict.py --image path/to/leaf.jpg --gradcam
```

---

## Streamlit App

Launch the premium web application:

```bash
streamlit run app.py
```

### Features:

- 🌙 **Dark theme** with emerald green accents and glassmorphism cards
- 📤 **Drag & drop** image upload (JPG/PNG)
- 🔬 **Real-time analysis** with confidence scores
- 🔥 **Grad-CAM heatmaps** showing which leaf regions influenced the prediction
- 📋 **Disease information** — symptoms, causes, prevention, and treatment
- 📊 **Top-3 predictions** with animated progress bars
- ⚠️ **Small dataset warning** for responsible AI use

---

## Architecture

```
Input Image (224×224×3)
        │
        ▼
┌─────────────────────┐
│  EfficientNet         │
│  Preprocessing        │
└──────────┬────────────┘
           ▼
┌─────────────────────┐
│  Data Augmentation    │  (training only)
│  Flip, Rotate, Zoom  │
│  Brightness, Contrast │
└──────────┬────────────┘
           ▼
┌─────────────────────┐
│  EfficientNetB0       │  (ImageNet pretrained)
│  Backbone             │
└──────────┬────────────┘
           ▼
   GlobalAveragePooling2D
           ▼
   BatchNorm → Dropout(0.3)
           ▼
   Dense(256, ReLU)
           ▼
   BatchNorm → Dropout(0.3)
           ▼
   Dense(16, Softmax)
           ▼
     Prediction
```

---

## Dataset Note

> ⚠️ **Small Dataset Warning**: This model was trained on approximately **1,098 training images** (~31–118 per class) and **198 test images** (11 per class). While transfer learning and data augmentation help compensate, predictions should be verified by agricultural experts. Some underrepresented classes (e.g., `apple leaf healthy` with only 31 images) may have lower accuracy.

---

## License

This project is for educational and research purposes.

---

*Built with ❤️ using TensorFlow, EfficientNet, and Streamlit*
