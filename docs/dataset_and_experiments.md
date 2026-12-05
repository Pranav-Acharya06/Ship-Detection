# Dataset History & Experiment Notes

## 1. Initial Baseline (`Seaships7000`)
- **Notebook**: `notebooks/01_initial_seaships7000.ipynb`
- **Source**: https://universe.roboflow.com/ships-tznqe/seaships7000-yxbuv/dataset/1
- **Classes (6)**: `bulk cargo carrier`, `container ship`, `fishing boat`, `general cargo ship`, `ore carrier`, `passenger ship`
- **Split**: 4,468 train / 1,116 val / 1,395 test (val carved at 20% from train)
- **Model & Results**: `yolo11n.pt`, 50 epochs, `imgsz=640`, `batch=16` on Tesla T4 -> **0.986 mAP@50**, **0.805 mAP@50-95** on validation.
- **Limitation**: Classes were overly granular (splitting cargo variants into bulk cargo, general cargo, ore carrier, container ship) and lacked broader vessel categories like sailboat or warship.

## 2. Final Generalized Dataset (`ship-avafs` v3)
- **Notebooks**: `notebooks/02_core_training_ship10k.ipynb`, `notebooks/03_final_yolov11_pipeline.ipynb`
- **Source**: https://universe.roboflow.com/ship-8qmp3/ship-avafs/dataset/3
- **Classes (6)**:
  | ID | Class Name | Train Instances | Valid Instances |
  |----|------------|----------------:|----------------:|
  | 0 | `cargoship` | 3,469 | 863 |
  | 1 | `cruise` | 366 | 112 |
  | 2 | `fishingboat` | 1,537 | 423 |
  | 3 | `passengership` | 667 | 140 |
  | 4 | `sailboat` | 534 | 106 |
  | 5 | `warship` | 3,816 | 986 |
- **Original Roboflow Split**: 8,000 train / 2,000 valid (no test folder).
- **Pipeline Split (`src/preprocessing/split_dataset.py`)**: Reserves 25% of `valid/` for an unseen `test/` split -> **8,000 train / 1,500 val / 500 test**.

## 3. Augmentation Strategy
To address class imbalance (especially `cruise`, `sailboat`, and `passengership`) and improve generalisation:
- **Online augmentations** (`configs/train_config.yaml`): `mosaic=1.0`, `mixup=0.15`, `scale=0.5`, `fliplr=0.5`, HSV colour jitter (`hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`), plus Ultralytics' built-in Albumentations transforms (`Blur`, `MedianBlur`, `ToGray`, `CLAHE`).
- **Offline augmentations** (`configs/augment_config.yaml` + `src/preprocessing/augment.py`): Horizontal flip, colour jitter, brightness/contrast, HSV shifts, blur, and small rotations targeted at minority classes (`[1, 3, 4]`).

## 4. Verified Test-Split Evaluation (`models/checkpoints/best.pt`, `YOLO11n`)
Evaluated locally across the 500-image `test` split (669 vessel instances):

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-------:|----------:|----------:|-------:|-------:|----------:|
| **All** | 500 | 669 | 0.947 | 0.953 | **0.976** | **0.792** |
| `cargoship` | 208 | 234 | 0.985 | 0.970 | 0.987 | 0.818 |
| `cruise` | 24 | 25 | 0.976 | 1.000 | 0.995 | 0.938 |
| `fishingboat` | 76 | 110 | 0.929 | 0.956 | 0.981 | 0.726 |
| `passengership` | 38 | 41 | 1.000 | 0.936 | 0.965 | 0.763 |
| `sailboat` | 25 | 28 | 0.821 | 0.929 | 0.960 | 0.800 |
| `warship` | 170 | 231 | 0.973 | 0.926 | 0.966 | 0.710 |

