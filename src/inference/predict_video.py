"""Run YOLOv11 inference on video files or live camera/RTSP streams."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.config import ensure_ultralytics_config_dir, load_yaml, resolve_device, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def predict_video(
    source: str | int,
    weights: str | Path = "models/checkpoints/best.pt",
    config_path: str | Path = "configs/inference_config.yaml",
    conf: float | None = None,
    iou: float | None = None,
    imgsz: int | None = None,
    device: str | int | None = None,
    output_dir: str | Path = "outputs/videos",
    name: str = "video_run",
) -> Path:
    """Run streaming YOLOv11 inference on a video file or stream URL."""
    ensure_ultralytics_config_dir()
    from ultralytics import YOLO

    cfg = load_yaml(config_path)
    weights_path = resolve_path(weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    src_str = str(source)
    if not src_str.isdigit() and not src_str.startswith(("rtsp://", "http://", "https://")):
        resolved_src = resolve_path(src_str)
        if not resolved_src.exists():
            raise FileNotFoundError(f"Video file not found: {resolved_src}")
        src_arg: str | int = str(resolved_src)
    else:
        src_arg = int(src_str) if src_str.isdigit() else src_str

    out_dir = resolve_path(output_dir)
    resolved_dev = resolve_device(device if device is not None else cfg.get("device", "auto"))

    logger.info("Running video inference on %s (device=%s)...", src_arg, resolved_dev)
    model = YOLO(str(weights_path))
    results = model.predict(
        source=src_arg,
        conf=float(conf if conf is not None else cfg.get("conf", 0.25)),
        iou=float(iou if iou is not None else cfg.get("iou", 0.45)),
        imgsz=int(imgsz if imgsz is not None else cfg.get("imgsz", 640)),
        save=True,
        project=str(out_dir),
        name=name,
        exist_ok=True,
        device=resolved_dev,
        stream=True,
    )

    frame_count = 0
    for _ in results:
        frame_count += 1

    result_dir = out_dir / name
    logger.info("Processed %d frames. Output saved to %s", frame_count, result_dir)
    return result_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLOv11 inference on a video or stream.")
    parser.add_argument("--source", required=True, help="Video file path, webcam index (0), or RTSP URL")
    parser.add_argument("--weights", default="models/checkpoints/best.pt")
    parser.add_argument("--config", default="configs/inference_config.yaml")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default="outputs/videos")
    parser.add_argument("--name", default="video_run")
    args = parser.parse_args()

    predict_video(
        source=args.source,
        weights=args.weights,
        config_path=args.config,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        output_dir=args.output_dir,
        name=args.name,
    )


if __name__ == "__main__":
    main()
