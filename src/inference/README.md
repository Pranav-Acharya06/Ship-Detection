# src/inference/

Scripts for running model inference on images and videos, and exporting trained weights.

## Implemented Scripts

| Script | Purpose |
|--------|---------|
| `predict_image.py` | Run detection on a single image or folder of images and save annotated images + `detections.json` |
| `predict_video.py` | Run streaming detection on a video file, webcam, or RTSP stream |
| `export_model.py` | Export trained `.pt` weights to ONNX / TorchScript in `models/exported/` |

## Usage
```bash
python -m src.inference.predict_image --source datasets/sample_images/ --weights models/checkpoints/best.pt
python -m src.inference.predict_video --source path/to/video.mp4 --weights models/checkpoints/best.pt
python -m src.inference.export_model --config configs/export_config.yaml
```
