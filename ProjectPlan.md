# Ship Detection — Project Plan

## Overview
End-to-end ship detection and classification pipeline using **YOLOv11**, trained on
satellite/aerial imagery. The system identifies and localises ships in images and video
streams, supporting both real-time inference and batch processing.

---

## Goals
- Achieve ≥ 0.85 mAP@0.5 on the validation set
- Support inference on static images, video files, and live streams
- Export a deployable model in ONNX format
- Produce a reproducible training pipeline with documented configs

---

## Milestones

| # | Phase | Description | Status |
|---|-------|-------------|--------|
| 1 | Data Collection | Gather raw satellite/aerial images with ship annotations | ⬜ Todo |
| 2 | Data Preprocessing | Clean, resize, normalise, and split dataset | ⬜ Todo |
| 3 | EDA | Exploratory data analysis and class distribution review | ⬜ Todo |
| 4 | Model Configuration | Set up YOLOv11 config (hyperparams, augmentations) | ⬜ Todo |
| 5 | Training | Train baseline model; iterate with hyperparameter tuning | ⬜ Todo |
| 6 | Evaluation | Compute mAP, precision, recall; generate confusion matrix | ⬜ Todo |
| 7 | Inference Pipeline | Build image/video inference scripts | ⬜ Todo |
| 8 | Model Export | Export to ONNX; validate exported model | ⬜ Todo |
| 9 | Documentation | Write final report and update README | ⬜ Todo |
| 10 | Presentation | Prepare slides and demo | ⬜ Todo |

---

## Dataset
- **Source**: TBD (e.g., SAR-Ship, DOTA, custom annotated imagery)
- **Format**: YOLO annotation format (`.txt` bounding boxes)
- **Split**: 70% train / 20% val / 10% test
- **Classes**: TBD (e.g., cargo ship, tanker, sailboat, military vessel)

---

## Model
- **Architecture**: YOLOv11 (Ultralytics)
- **Backbone**: CSPDarknet / C3k2
- **Input size**: 640×640 (default)
- **Pre-trained weights**: YOLOv11n / YOLOv11s (ImageNet)

---

## Tech Stack
| Category | Tool |
|----------|------|
| Framework | Ultralytics YOLOv11 |
| Language | Python 3.11 |
| Deep Learning | PyTorch |
| Image Processing | OpenCV, Pillow |
| Augmentation | Albumentations |
| Experiment Tracking | WandB / MLflow (optional) |
| Notebooks | Jupyter |
| Export | ONNX, TorchScript |

---

## Folder Structure
```
Ship-Detection/
├── configs/          # YAML configs for training and inference
├── datasets/         # Raw, processed, and final datasets
├── docs/             # Documentation and references
├── models/           # Checkpoints and exported models
├── notebooks/        # Jupyter notebooks for EDA and experiments
├── outputs/          # Predictions, metrics, videos, images
├── presentation/     # Slides, reports, and assets
├── src/              # Source code (preprocessing, training, inference, evaluation)
└── tests/            # Unit and integration tests
```

---

## Notes
- All large files (weights, datasets, outputs) are excluded via `.gitignore`
- Configs are version-controlled; dataset paths use relative references
- Training runs are logged to `runs/` (gitignored)
