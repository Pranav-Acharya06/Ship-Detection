# Ship Detection — Project Plan

## Overview
End-to-end maritime vessel detection and classification pipeline using **YOLOv11**, trained on the 6-class Roboflow `ship-avafs` v3 dataset. Supports dataset preparation, offline/online augmentation, training, evaluation, image/video inference, and ONNX export.

---

## Goals
- Achieve ≥ 0.85 mAP@0.5 on the validation/test set across 6 vessel classes
- Support inference on static images, video files, and live streams
- Export a deployable model in ONNX format
- Maintain a reproducible, config-driven Python pipeline (`src/` + `configs/`)

---

## Milestones

| # | Phase | Description | Status |
|---|-------|-------------|--------|
| 1 | Data Collection | Selected `ship-avafs` v3 (10k images) after initial `Seaships7000` baseline | ✅ Done |
| 2 | Data Preprocessing | Automated Roboflow download, train/val/test split, resize, offline aug | ✅ Done |
| 3 | EDA | Class distribution summary & sample bbox preview (`visualize_annotations.py`) | ✅ Done |
| 4 | Model Configuration | YAML configs for dataset, training, inference, export, augmentation | ✅ Done |
| 5 | Training | Colab runs (`yolo11n`/`yolo11m`) + local CLI (`src/training/train.py`) | ✅ Done |
| 6 | Evaluation | JSON/CSV metrics (`evaluate.py`) & latency/FPS (`benchmark.py`) | ✅ Done |
| 7 | Inference Pipeline | Image, video, and stream inference (`src/inference/`) | ✅ Done |
| 8 | Model Export | ONNX / TorchScript export (`src/inference/export_model.py`) | ✅ Done |
| 9 | Documentation | Updated `README.md`, module docs, and `docs/dataset_and_experiments.md` | ✅ Done |
| 10 | Testing & Demo | Unit/smoke tests in `tests/` passing; sample inference verified | ✅ Done |

---

## Dataset
- **Source**: [Roboflow `ship-8qmp3/ship-avafs/3`](https://universe.roboflow.com/ship-8qmp3/ship-avafs/dataset/3) (10,000 images)
- **Format**: YOLO annotation format (`.txt` bounding boxes)
- **Split**: 8,000 train / 1,500 val / 500 test (25% of `valid/` reserved for `test/`)
- **Classes (6)**: `cargoship`, `cruise`, `fishingboat`, `passengership`, `sailboat`, `warship`

---

## Model
- **Architecture**: YOLOv11 (Ultralytics)
- **Input size**: 640×640
- **Pre-trained weights**: `yolo11n.pt` / `yolo11s.pt` / `yolo11m.pt`
