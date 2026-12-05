"""Dataset EDA: class distribution summary and sample bounding-box visualisations."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import load_yaml, resolve_path
from src.utils.io_utils import (
    count_class_instances,
    find_label_for_image,
    list_images,
    parse_class_names,
    read_yolo_labels,
)
from src.utils.logger import get_logger
from src.utils.visualize import bgr_to_rgb, draw_yolo_boxes

logger = get_logger(__name__)


def summarize_dataset(dataset_yaml: str | Path = "configs/dataset.yaml") -> dict[str, dict[str, int]]:
    """Compute per-split image counts and per-class instance counts."""
    cfg = load_yaml(dataset_yaml)
    root = resolve_path(cfg.get("path", "datasets/final"))
    class_names = parse_class_names(cfg["names"])

    summary: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        img_dir = root / cfg[split]
        lbl_dir = Path(str(img_dir).replace("images", "labels"))
        imgs = list_images(img_dir)
        counts = count_class_instances(lbl_dir)

        split_stats = {"_total_images": len(imgs)}
        for cls_id, cls_name in class_names.items():
            split_stats[cls_name] = counts.get(cls_id, 0)
        summary[split] = split_stats

        logger.info("=== %s (%d images) ===", split.upper(), len(imgs))
        for cls_id, cls_name in class_names.items():
            logger.info("  %-15s: %d", cls_name, counts.get(cls_id, 0))

    return summary


def save_annotation_grid(
    dataset_yaml: str | Path = "configs/dataset.yaml",
    split: str = "train",
    num_samples: int = 4,
    output_path: str | Path = "outputs/images/annotations_preview.png",
    seed: int = 42,
) -> Path | None:
    """Render a 2x2 grid of sample images with ground-truth bounding boxes."""
    cfg = load_yaml(dataset_yaml)
    root = resolve_path(cfg.get("path", "datasets/final"))
    class_names = parse_class_names(cfg["names"])

    img_dir = root / cfg[split]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    images = list_images(img_dir)
    if not images:
        logger.warning("No images found in %s", img_dir)
        return None

    rng = random.Random(seed)
    chosen = rng.sample(images, min(num_samples, len(images)))

    cols = 2
    rows = (len(chosen) + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 6 * rows))
    axes_flat = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for ax, img_path in zip(axes_flat, chosen):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        boxes = read_yolo_labels(find_label_for_image(img_path, lbl_dir))
        drawn = draw_yolo_boxes(img_bgr, boxes, class_names=class_names)
        ax.imshow(bgr_to_rgb(drawn))
        ax.set_title(img_path.name, fontsize=10)
        ax.axis("off")

    for ax in axes_flat[len(chosen):]:
        ax.axis("off")

    out = resolve_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Saved annotation preview grid to %s", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect class distribution and preview YOLO labels.")
    parser.add_argument("--dataset-yaml", default="configs/dataset.yaml")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--output", default="outputs/images/annotations_preview.png")
    args = parser.parse_args()

    summarize_dataset(args.dataset_yaml)
    save_annotation_grid(
        dataset_yaml=args.dataset_yaml,
        split=args.split,
        num_samples=args.samples,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
