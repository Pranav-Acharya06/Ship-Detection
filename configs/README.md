# configs/

YAML configuration files for training, inference, and dataset setup.
All configs are version-controlled.

## Planned Files

| File | Purpose |
|------|---------|
| `dataset.yaml` | Dataset paths and class definitions for Ultralytics |
| `train_config.yaml` | Training hyperparameters (epochs, batch size, LR, augmentations) |
| `inference_config.yaml` | Inference settings (confidence threshold, IoU, device) |
| `export_config.yaml` | Model export format and options |

## Example `dataset.yaml`
```yaml
path: datasets/final
train: images/train
val: images/val
test: images/test

nc: 1          # number of classes
names:
  0: ship
```
