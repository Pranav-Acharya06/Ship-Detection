# src/training/

Entry points and utilities for training the YOLOv11 model.

## Planned Scripts

| Script | Purpose |
|--------|---------|
| `train.py` | Main training entry point — loads config and launches Ultralytics trainer |
| `hyperparameter_search.py` | Automated hyperparameter tuning (e.g., Ultralytics tune API) |
| `callbacks.py` | Custom Ultralytics training callbacks (e.g., extra logging) |

## Usage (once implemented)
```bash
python src/training/train.py --config configs/train_config.yaml
```
