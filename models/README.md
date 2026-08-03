# models/

Trained model weights and exported model files.
All files in this folder are gitignored — never commit large binary weights.

## Subfolders

| Folder | Contents |
|--------|---------|
| `checkpoints/` | `.pt` weight files saved during and after training (e.g., `best.pt`, `last.pt`) |
| `exported/` | Converted model files for deployment (ONNX, TorchScript, TFLite, etc.) |

## Naming Convention
```
checkpoints/
├── yolov11s_ship_v1_best.pt
├── yolov11s_ship_v1_last.pt
└── ...

exported/
├── yolov11s_ship_v1.onnx
└── ...
```
