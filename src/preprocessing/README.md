# src/preprocessing/

Scripts for downloading, splitting, resizing, augmenting, and inspecting the dataset.

## Implemented Scripts

| Script | Purpose |
|--------|---------|
| `download_dataset.py` | Download `ship-8qmp3/ship-avafs` v3 from Roboflow or extract a local `.zip` to `datasets/raw/` |
| `split_dataset.py` | Organise raw splits into `datasets/final/` (`train`/`val`/`test`), carving 25% of `valid/` to `test/` if absent |
| `augment.py` | Offline augmentation (flip, colour jitter, brightness/contrast, HSV, blur, rotation) targeting minority classes |
| `resize.py` | Resize images to target square dimensions (default 640×640) |
| `visualize_annotations.py` | Print per-split class distributions and save sample bounding-box grid previews |

## Usage
```bash
python -m src.preprocessing.split_dataset --raw-dir datasets/raw --final-dir datasets/final
python -m src.preprocessing.augment --config configs/augment_config.yaml
python -m src.preprocessing.visualize_annotations --dataset-yaml configs/dataset.yaml
```
