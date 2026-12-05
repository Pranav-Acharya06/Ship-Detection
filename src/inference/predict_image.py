"""Run YOLOv11 inference on a single image or a directory of images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.utils.config import ensure_ultralytics_config_dir, load_yaml, resolve_device, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def predict_images(
    config_path: str | Path = "configs/inference_config.yaml",
    weights: str | Path | None = None,
    source: str | Path | None = None,
    conf: float | None = None,
    iou: float | None = None,
    imgsz: int | None = None,
    device: str | int | None = None,
    save_json: bool = True,
) -> list[dict[str, Any]]:
    """Run ship detection on image(s) and save annotated predictions + JSON summary."""
    ensure_ultralytics_config_dir()
    from ultralytics import YOLO

    cfg = load_yaml(config_path)
    weights_path = resolve_path(weights or cfg.get("weights", "models/checkpoints/best.pt"))
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found at {weights_path}. "
            "Place your best.pt in models/checkpoints/best.pt or pass --weights."
        )

    source_val = source or cfg.get("source", "datasets/sample_images/")
    source_path = resolve_path(source_val) if not str(source_val).startswith(("http://", "https://")) else source_val
    if isinstance(source_path, Path) and not source_path.exists():
        raise FileNotFoundError(f"Inference source not found: {source_path}")

    project_dir = resolve_path(cfg.get("project", "outputs/predictions"))
    run_name = str(cfg.get("name", "run1"))
    resolved_dev = resolve_device(device if device is not None else cfg.get("device", "auto"))

    logger.info("Running image inference with %s on %s", weights_path, source_path)
    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(source_path),
        conf=float(conf if conf is not None else cfg.get("conf", 0.25)),
        iou=float(iou if iou is not None else cfg.get("iou", 0.45)),
        max_det=int(cfg.get("max_det", 300)),
        imgsz=int(imgsz if imgsz is not None else cfg.get("imgsz", 640)),
        save=bool(cfg.get("save", True)),
        save_txt=bool(cfg.get("save_txt", False)),
        save_conf=bool(cfg.get("save_conf", False)),
        project=str(project_dir),
        name=run_name,
        exist_ok=bool(cfg.get("exist_ok", True)),
        device=resolved_dev,
        stream=True,
    )

    detections_summary: list[dict[str, Any]] = []
    for res in results:
        names = res.names or model.names
        boxes_out = []
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls.item())
                score = float(box.conf.item())
                xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                boxes_out.append({
                    "class_id": cls_id,
                    "class_name": names.get(cls_id, str(cls_id)),
                    "confidence": round(score, 4),
                    "bbox_xyxy": xyxy,
                })

        img_name = Path(res.path).name
        if boxes_out:
            summary_str = ", ".join(f"{b['class_name']} ({b['confidence']:.1%})" for b in boxes_out)
            logger.info("%s -> %s", img_name, summary_str)
        else:
            logger.info("%s -> No ships detected.", img_name)

        detections_summary.append({"image": img_name, "detections": boxes_out})

    if save_json:
        out_dir = project_dir / run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        json_file = out_dir / "detections.json"
        json_file.write_text(json.dumps(detections_summary, indent=2), encoding="utf-8")
        logger.info("Saved detection summary to %s", json_file)

    return detections_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLOv11 image inference.")
    parser.add_argument("--config", default="configs/inference_config.yaml")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    predict_images(
        config_path=args.config,
        weights=args.weights,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )


if __name__ == "__main__":
    main()
