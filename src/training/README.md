# src/training/

Entry point for training the YOLOv11 model.

## Implemented Scripts

| Script | Purpose |
|--------|---------|
| `train.py` | Main training entry point — loads `configs/train_config.yaml`, resolves dataset paths, trains via Ultralytics, and copies `best.pt`/`last.pt` to `models/checkpoints/` |

## Usage
```bash
python -m src.training.train --config configs/train_config.yaml
```
