# datasets/

All dataset files live here, organised by processing stage.
This entire folder is gitignored — do not commit raw or processed data.

## Subfolders

| Folder | Purpose |
|--------|---------|
| `raw/` | Original, unmodified images and annotation files as downloaded |
| `processed/` | Cleaned, resized, and normalised data ready for splitting |
| `final/` | Final train/val/test splits in YOLO format |
| `sample_images/` | A small set of representative images safe to commit for demos |

## Expected YOLO Structure (inside `final/`)
```
final/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```
