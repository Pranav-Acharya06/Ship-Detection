# configs/

YAML configuration files for dataset setup, augmentation, training, inference, and export.
All configs are version-controlled.

## Files

| File | Purpose |
|------|---------|
| `dataset.yaml` | Dataset paths and 6-class definitions (`ship-avafs` v3) |
| `train_config.yaml` | Training hyperparameters (model, epochs, batch size, LR, online augmentations) |
| `augment_config.yaml` | Offline minority-class augmentation parameters |
| `inference_config.yaml` | Inference settings (weights, source, confidence/IoU thresholds, device) |
| `export_config.yaml` | Model export format and options (`onnx`, `imgsz`, `opset`, `simplify`) |
