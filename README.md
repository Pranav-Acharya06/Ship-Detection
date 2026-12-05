# 🚢 Ship Detection using YOLOv11

End-to-end maritime vessel detection and classification pipeline built with **Ultralytics YOLOv11**, supporting dataset download/preparation, offline & online augmentation, training, evaluation, image/video inference, and ONNX export.

---

## 📖 Overview

This repository restructures the original Google Colab experimentation (`notebooks/`) into a reproducible, config-driven Python pipeline (`src/` and `configs/`).

- **Dataset**: [ship-avafs v3 on Roboflow Universe](https://universe.roboflow.com/ship-8qmp3/ship-avafs/dataset/3) (10,000 images across 6 generalised vessel classes)
- **Model**: Ultralytics YOLOv11 (`yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`)
- **Classes (`nc: 6`)**:
  - `0`: `cargoship`
  - `1`: `cruise`
  - `2`: `fishingboat`
  - `3`: `passengership`
  - `4`: `sailboat`
  - `5`: `warship`

> See [docs/dataset_and_experiments.md](docs/dataset_and_experiments.md) for the progression from `Seaships7000` to `ship-avafs` v3 and the augmentation strategy.

---

## 📂 Where to Put Your Existing Files

If you already downloaded the dataset or trained weights (`best.pt`) on Colab/Kaggle, place them here:

| Asset | Target Location | Notes |
|---|---|---|
| Raw dataset `.zip` or extracted Roboflow folder (`train/`, `valid/`, `data.yaml`) | `datasets/raw/` | Run `prepare` stage afterwards to build `datasets/final/` |
| Already-split dataset (`images/{train,val,test}`, `labels/{train,val,test}`) | `datasets/final/` | Matches `configs/dataset.yaml` directly |
| Trained checkpoint (`best.pt`, optional `last.pt`) | `models/checkpoints/best.pt` | Included in repo (`YOLO11n`, 5.2 MB) for ready-to-run inference & evaluation |
| Small demo/smoke-test images (< 20 files) | `datasets/sample_images/` | Default input folder for image inference (6 sample images included) |

---

## 🛠️ Setup

1. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   > Optional: Install `roboflow` (included in `requirements.txt`) if downloading directly via API, and `albumentations` for full offline augmentation (an OpenCV fallback is built in if Albumentations is absent).

---

## 🚀 Running the Pipeline

You can run any stage via the unified CLI (`scripts/run_pipeline.py`) or via individual `python -m src.<module>` commands from the repository root.

### 1. Download or Extract Dataset
- **Option A — From Roboflow API** (set your key in the environment, never commit it):
  ```bash
  # Windows PowerShell: $env:ROBOFLOW_API_KEY="your_key"
  # Linux/macOS:        export ROBOFLOW_API_KEY="your_key"
  python scripts/run_pipeline.py --stage download
  ```
- **Option B — From a local `.zip` file**:
  ```bash
  python scripts/run_pipeline.py --stage download --zip path/to/ship-avafs.zip
  ```
- **Option C — Manual placement**: Copy your `.zip` or extracted Roboflow folder directly into `datasets/raw/` (the `prepare` stage auto-extracts `.zip` files in `datasets/raw/`).

### 2. Prepare Train / Val / Test Splits
Converts `datasets/raw/` into the canonical YOLO layout in `datasets/final/` (`images/{train,val,test}` and `labels/{train,val,test}`), automatically carving 25% of `valid/` (500 images) into `test/` when no `test/` split is present:
```bash
python scripts/run_pipeline.py --stage prepare
# or directly:
python -m src.preprocessing.split_dataset --raw-dir datasets/raw --final-dir datasets/final
```

### 3. (Optional) Offline Augmentation for Minority Classes
Applies horizontal flip, colour jitter, brightness/contrast, HSV shifts, blur, and slight rotation to minority classes (`cruise`, `passengership`, `sailboat`) configured in `configs/augment_config.yaml`:
```bash
python scripts/run_pipeline.py --stage augment
# or directly:
python -m src.preprocessing.augment --config configs/augment_config.yaml
```

### 4. Inspect Dataset & Annotation Previews (EDA)
Prints per-split class counts and saves a bounding-box grid to `outputs/images/annotations_preview.png`:
```bash
python scripts/run_pipeline.py --stage eda
```

### 5. Train YOLOv11
Uses `configs/train_config.yaml` (default: `yolo11m.pt`, 50 epochs, batch 16, `imgsz=640`, online `mosaic`, `mixup`, `scale`, `fliplr`, `hsv_*`) and copies `best.pt` and `last.pt` to `models/checkpoints/`:
```bash
python scripts/run_pipeline.py --stage train
# With CLI overrides (e.g. quick CPU/nano test):
python -m src.training.train --model yolo11n.pt --epochs 50 --batch 16 --device 0
```

### 6. Evaluate Model
Computes Precision, Recall, F1, mAP@50, and mAP@50-95 on `val` or `test`, saving plots and reports to `outputs/metrics/`:
```bash
python scripts/run_pipeline.py --stage eval --split test --weights models/checkpoints/best.pt
```
To benchmark latency (ms/image) and FPS (works with `.pt` or `.onnx`):
```bash
python -m src.evaluation.benchmark --weights models/checkpoints/best.pt
```

### 7. Run Inference (Single Image, Folder & Video)
Outputs (annotated visuals + `detections.json` with predicted class, confidence, and bounding boxes) are saved to `outputs/predictions/run1/`:
- **Single Image**:
  ```bash
  python scripts/run_pipeline.py --stage predict --source path/to/ship.jpg --weights models/checkpoints/best.pt
  # or directly:
  python -m src.inference.predict_image --source path/to/ship.jpg --weights models/checkpoints/best.pt
  ```
- **Folder of Images** (defaults to `datasets/sample_images/`):
  ```bash
  python scripts/run_pipeline.py --stage predict --source datasets/sample_images/ --weights models/checkpoints/best.pt
  ```
- **Video / Webcam / RTSP Stream**:
  ```bash
  python -m src.inference.predict_video --source path/to/video.mp4 --weights models/checkpoints/best.pt
  ```

### 8. Export Model (ONNX / TorchScript)
Exports `models/checkpoints/best.pt` to `models/exported/` using `configs/export_config.yaml`:
```bash
python scripts/run_pipeline.py --stage export
```

### Run Full Pipeline End-to-End
Once data is in `datasets/raw/`:
```bash
python scripts/run_pipeline.py --stage all
```

---

## 📊 Model Performance (`best.pt` on 500-Image Test Split)

Evaluated using `models/checkpoints/best.pt` (`YOLO11n`, 2.58M parameters, 6.4 GFLOPs) across 500 unseen test images (669 vessel instances):

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|---:|
| **All Classes** | **500** | **669** | **0.9473** | **0.9528** | **0.9758** | **0.7924** |
| `cargoship` | 208 | 234 | 0.985 | 0.970 | 0.987 | 0.818 |
| `cruise` | 24 | 25 | 0.976 | 1.000 | 0.995 | 0.938 |
| `fishingboat` | 76 | 110 | 0.929 | 0.956 | 0.981 | 0.726 |
| `passengership` | 38 | 41 | 1.000 | 0.936 | 0.965 | 0.763 |
| `sailboat` | 25 | 28 | 0.821 | 0.929 | 0.960 | 0.800 |
| `warship` | 170 | 231 | 0.973 | 0.926 | 0.966 | 0.710 |

- **Overall F1 Score**: `0.9501`
- **CPU Benchmark** (`640×640`, Intel Core i5-8350U): `103.82 ms/img` (`9.63 FPS`)

### Evaluation & Prediction Visuals

![Test Split Sample Predictions](presentation/assets/images/test_predictions_grid.jpg)

| Precision-Recall Curve | Normalized Confusion Matrix |
|---|---|
| ![PR Curve](presentation/assets/images/BoxPR_curve.png) | ![Confusion Matrix](presentation/assets/images/confusion_matrix_normalized.png) |

---

## 🧪 Running Tests

Unit tests cover config resolution, YOLO I/O helpers, dataset splitting, offline augmentation, and mocked inference/training/evaluation workflows (no GPU or full dataset required):
```bash
pytest tests/ -v
```

---

## 📂 Project Structure

```text
Ship-Detection-Yolov11/
├── configs/
│   ├── dataset.yaml               # 6-class ship-avafs dataset definition
│   ├── train_config.yaml          # YOLOv11 training hyperparameters & online augmentations
│   ├── inference_config.yaml      # Image/folder inference defaults
│   ├── export_config.yaml         # ONNX / TorchScript export settings
│   └── augment_config.yaml        # Offline minority-class augmentation settings
├── datasets/
│   ├── raw/                       # Place downloaded Roboflow zip / folder here (gitignored)
│   ├── processed/                 # Intermediate data (gitignored)
│   ├── final/                     # Canonical train/val/test YOLO splits (gitignored)
│   └── sample_images/             # Small sample images for quick inference smoke tests
├── docs/
│   └── dataset_and_experiments.md # History from Seaships7000 -> ship-avafs v3
├── models/
│   ├── checkpoints/               # Place best.pt / last.pt here (gitignored)
│   └── exported/                  # Exported .onnx / .torchscript models (gitignored)
├── notebooks/                     # Reference Colab notebooks (chronological)
├── outputs/                       # Predictions, metrics, videos, EDA visuals (gitignored)
├── scripts/
│   └── run_pipeline.py            # Unified pipeline CLI
├── src/
│   ├── preprocessing/             # download_dataset, split_dataset, augment, resize, visualize_annotations
│   ├── training/                  # train.py
│   ├── evaluation/                # evaluate.py, benchmark.py
│   ├── inference/                 # predict_image.py, predict_video.py, export_model.py
│   └── utils/                     # config, logger, io_utils, visualize, metrics
├── tests/                         # Pytest unit & smoke tests
├── ProjectPlan.md
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Roadmap

- [x] Environment setup & project structure
- [x] Initial baseline experiment on `Seaships7000` (`yolo11n`)
- [x] Final 6-class dataset selection (`ship-avafs` v3) & Colab training (`yolo11m` / `yolo11n`)
- [x] Modular production pipeline (`src/`, `configs/`, `scripts/run_pipeline.py`)
- [x] Offline & online augmentation workflow
- [x] Evaluation, benchmarking, image/video inference, and ONNX export scripts
- [x] Unit & smoke test suite (`tests/`)
- [ ] (Optional) Web demonstration app
