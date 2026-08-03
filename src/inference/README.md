# src/inference/

Scripts for running model inference on images and video.

## Planned Scripts

| Script | Purpose |
|--------|---------|
| `predict_image.py` | Run detection on a single image or folder of images |
| `predict_video.py` | Run detection on a video file, output annotated video |
| `predict_stream.py` | Real-time inference on a webcam or RTSP stream |
| `export_model.py` | Export trained `.pt` weights to ONNX / TorchScript |

## Usage (once implemented)
```bash
python src/inference/predict_image.py --source datasets/sample_images/ --weights models/checkpoints/best.pt
```
