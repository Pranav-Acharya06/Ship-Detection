"""Main training entry point for YOLOv11 Ship Detection."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from src.utils.config import (
    ensure_ultralytics_config_dir,
    load_yaml,
    prepare_runtime_dataset_yaml,
    resolve_device,
    resolve_path,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Keys in train_config.yaml that are handled by our wrapper rather than Ultralytics trainer
_WRAPPER_ONLY_KEYS = {"copy_best_to_root"}


def train_model(
    config_path: str | Path = "configs/train_config.yaml",
    overrides: dict[str, Any] | None = None,
) -> Path:
    """Train a YOLOv11 model using YAML configuration and optional CLI overrides."""
    ensure_ultralytics_config_dir()
    from ultralytics import YOLO

    cfg = load_yaml(config_path)
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v

    copy_best_to_root = bool(cfg.get("copy_best_to_root", True))
    model_name = str(cfg.pop("model", "yolo11m.pt"))
    data_yaml = cfg.pop("data", "configs/dataset.yaml")

    resolved_data_yaml = prepare_runtime_dataset_yaml(data_yaml)
    project_dir = resolve_path(cfg.pop("project", "models/checkpoints"))
    run_name = str(cfg.pop("name", "ship10k_yolo11m"))
    device = resolve_device(cfg.pop("device", "auto"))

    train_kwargs = {k: v for k, v in cfg.items() if k not in _WRAPPER_ONLY_KEYS}

    logger.info("Loading base model: %s", model_name)
    model = YOLO(model_name)

    logger.info("Starting training (device=%s, project=%s, name=%s)", device, project_dir, run_name)
    model.train(
        data=str(resolved_data_yaml),
        project=str(project_dir),
        name=run_name,
        device=device,
        **train_kwargs,
    )

    weights_dir = project_dir / run_name / "weights"
    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"

    if copy_best_to_root:
        for src_w, target_name in ((best_pt, "best.pt"), (last_pt, "last.pt")):
            if src_w.exists():
                dst_w = project_dir / target_name
                shutil.copy2(src_w, dst_w)
                logger.info("Copied %s -> %s", src_w, dst_w)

    logger.info("Training complete. Best weights: %s", best_pt)
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv11 Ship Detection model.")
    parser.add_argument("--config", default="configs/train_config.yaml", help="Path to train_config.yaml")
    parser.add_argument("--model", default=None, help="Override model weights (e.g. yolo11n.pt, yolo11m.pt)")
    parser.add_argument("--data", default=None, help="Override dataset YAML path")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size")
    parser.add_argument("--device", default=None, help="Override device (e.g. 0, cpu, auto)")
    parser.add_argument("--name", default=None, help="Override run name")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()

    overrides = {
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "name": args.name,
        "resume": True if args.resume else None,
    }
    train_model(config_path=args.config, overrides=overrides)


if __name__ == "__main__":
    main()
