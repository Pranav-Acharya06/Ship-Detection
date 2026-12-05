"""Unified CLI entry point for running the Ship Detection YOLOv11 pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repository root is on sys.path when executed as `python scripts/run_pipeline.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.evaluate import evaluate_model
from src.inference.export_model import export_model
from src.inference.predict_image import predict_images
from src.preprocessing.augment import run_offline_augmentation
from src.preprocessing.download_dataset import download_roboflow_dataset, extract_zip_dataset
from src.preprocessing.split_dataset import prepare_dataset_splits
from src.preprocessing.visualize_annotations import save_annotation_grid, summarize_dataset
from src.training.train import train_model
from src.utils.config import load_yaml
from src.utils.logger import get_logger

logger = get_logger("pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ship Detection YOLOv11 pipeline stages.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["download", "prepare", "augment", "eda", "train", "eval", "predict", "export", "all"],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--zip", dest="zip_path", default=None, help="Local dataset zip (for download stage)")
    parser.add_argument("--weights", default="models/checkpoints/best.pt", help="Model weights for eval/predict/export")
    parser.add_argument("--source", default="datasets/sample_images/", help="Image/folder source for predict stage")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="Split for eval stage")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch", type=int, default=None, help="Override training batch size")
    parser.add_argument("--device", default=None, help="Device override (0, cpu, auto)")
    args = parser.parse_args()

    stages = (
        ["prepare", "eda", "train", "eval", "predict", "export"]
        if args.stage == "all"
        else [args.stage]
    )

    for stage in stages:
        logger.info(">>> Running stage: %s", stage.upper())
        if stage == "download":
            if args.zip_path:
                extract_zip_dataset(args.zip_path, "datasets/raw")
            else:
                download_roboflow_dataset(output_dir="datasets/raw")
        elif stage == "prepare":
            prepare_dataset_splits()
        elif stage == "augment":
            aug_cfg = load_yaml("configs/augment_config.yaml")
            run_offline_augmentation(aug_cfg)
        elif stage == "eda":
            summarize_dataset("configs/dataset.yaml")
            save_annotation_grid("configs/dataset.yaml")
        elif stage == "train":
            train_model(
                config_path="configs/train_config.yaml",
                overrides={"epochs": args.epochs, "batch": args.batch, "device": args.device},
            )
        elif stage == "eval":
            evaluate_model(weights=args.weights, split=args.split, device=args.device or "auto")
        elif stage == "predict":
            predict_images(weights=args.weights, source=args.source, device=args.device)
        elif stage == "export":
            export_model(weights=args.weights)


if __name__ == "__main__":
    main()
