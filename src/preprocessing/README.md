# src/preprocessing/

Scripts for preparing the dataset before training.

## Planned Scripts

| Script | Purpose |
|--------|---------|
| `resize.py` | Resize images to target resolution (default 640×640) |
| `normalize.py` | Normalise pixel values and convert colour spaces |
| `augment.py` | Offline augmentation using Albumentations |
| `split_dataset.py` | Split data into train / val / test sets |
| `convert_annotations.py` | Convert annotations to YOLO `.txt` format |
| `visualize_annotations.py` | Sanity-check bounding boxes on sample images |
