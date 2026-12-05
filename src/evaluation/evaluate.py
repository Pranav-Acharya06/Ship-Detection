"""Evaluate trained YOLOv11 weights on val or test splits and export metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.utils.config import (
    ensure_ultralytics_config_dir,
    load_yaml,
    prepare_runtime_dataset_yaml,
    resolve_device,
    resolve_path,
)
from src.utils.io_utils import parse_class_names
from src.utils.logger import get_logger
from src.utils.metrics import extract_ultralytics_metrics

logger = get_logger(__name__)


def evaluate_model(
    weights: str | Path = "models/checkpoints/best.pt",
    dataset_yaml: str | Path = "configs/dataset.yaml",
    split: str = "val",
    imgsz: int = 640,
    batch: int = 16,
    conf: float = 0.001,
    iou: float = 0.6,
    device: str | int = "auto",
    output_dir: str | Path = "outputs/metrics",
) -> dict[str, Any]:
    """Run Ultralytics validation and save JSON + CSV reports to `output_dir`."""
    ensure_ultralytics_config_dir()
    from ultralytics import YOLO

    weights_path = resolve_path(weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Trained weights not found at {weights_path}. "
            "Place your best.pt in models/checkpoints/best.pt or pass --weights."
        )

    dataset_cfg = load_yaml(dataset_yaml)
    class_names = parse_class_names(dataset_cfg["names"])
    resolved_data_yaml = prepare_runtime_dataset_yaml(dataset_yaml)
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_dev = resolve_device(device)

    logger.info("Evaluating %s on '%s' split (device=%s)...", weights_path, split, resolved_dev)
    model = YOLO(str(weights_path))
    val_results = model.val(
        data=str(resolved_data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        conf=conf,
        iou=iou,
        device=resolved_dev,
        project=str(out_dir),
        name=f"eval_{split}",
        exist_ok=True,
        plots=True,
    )

    summary = extract_ultralytics_metrics(val_results, class_names=class_names)
    summary["weights"] = str(weights_path)
    summary["split"] = split

    json_path = out_dir / f"evaluation_{split}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = out_dir / f"per_class_{split}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_name", "class_id", "precision", "recall", "f1", "mAP50", "mAP50_95"],
        )
        writer.writeheader()
        for cls_name, stats in summary["per_class"].items():
            writer.writerow({"class_name": cls_name, **stats})

    logger.info(
        "Results (%s) -> P: %.4f | R: %.4f | F1: %.4f | mAP@50: %.4f | mAP@50-95: %.4f",
        split,
        summary["precision"],
        summary["recall"],
        summary["f1"],
        summary["mAP50"],
        summary["mAP50_95"],
    )
    logger.info("Saved evaluation report to %s and %s", json_path, csv_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv11 Ship Detection model.")
    parser.add_argument("--weights", default="models/checkpoints/best.pt")
    parser.add_argument("--data", default="configs/dataset.yaml")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="outputs/metrics")
    args = parser.parse_args()

    evaluate_model(
        weights=args.weights,
        dataset_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
