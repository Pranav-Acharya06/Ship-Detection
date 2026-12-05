"""Offline image and YOLO bounding-box augmentation for class balancing and robustness."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils.config import load_yaml, resolve_path
from src.utils.io_utils import (
    count_class_instances,
    find_label_for_image,
    list_images,
    read_yolo_labels,
    write_yolo_labels,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _clip_yolo_boxes(
    boxes: list[tuple[int, float, float, float, float]],
    min_size: float = 1e-3,
) -> list[tuple[int, float, float, float, float]]:
    """Clamp YOLO boxes to `[0, 1]` and drop degenerate boxes."""
    valid: list[tuple[int, float, float, float, float]] = []
    for cls_id, xc, yc, w, h in boxes:
        x1 = max(0.0, xc - w / 2.0)
        y1 = max(0.0, yc - h / 2.0)
        x2 = min(1.0, xc + w / 2.0)
        y2 = min(1.0, yc + h / 2.0)
        nw = x2 - x1
        nh = y2 - y1
        if nw >= min_size and nh >= min_size:
            valid.append((int(cls_id), (x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh))
    return valid


def _augment_with_albumentations(
    image_bgr: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Apply Albumentations spatial + colour pipeline to BGR image and YOLO boxes."""
    import albumentations as A

    transform = A.Compose(
        [
            A.HorizontalFlip(p=float(cfg.get("horizontal_flip_p", 0.5))),
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.25,
                hue=0.05,
                p=float(cfg.get("color_jitter_p", 0.7)),
            ),
            A.RandomBrightnessContrast(p=float(cfg.get("brightness_contrast_p", 0.5))),
            A.HueSaturationValue(
                hue_shift_limit=15,
                sat_shift_limit=25,
                val_shift_limit=20,
                p=float(cfg.get("hue_saturation_p", 0.5)),
            ),
            A.GaussianBlur(blur_limit=(3, 5), p=float(cfg.get("blur_p", 0.15))),
            A.Rotate(
                limit=int(cfg.get("rotate_limit", 10)),
                border_mode=cv2.BORDER_REFLECT_101,
                p=float(cfg.get("rotate_p", 0.3)),
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=float(cfg.get("min_bbox_visibility", 0.35)),
        ),
    )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    bboxes = [(xc, yc, w, h) for _, xc, yc, w, h in boxes]
    class_labels = [cls_id for cls_id, *_ in boxes]

    transformed = transform(image=image_rgb, bboxes=bboxes, class_labels=class_labels)
    out_bgr = cv2.cvtColor(transformed["image"], cv2.COLOR_RGB2BGR)
    out_boxes = [
        (int(cls_id), float(xc), float(yc), float(w), float(h))
        for cls_id, (xc, yc, w, h) in zip(transformed["class_labels"], transformed["bboxes"])
    ]
    return out_bgr, _clip_yolo_boxes(out_boxes)


def _augment_with_opencv(
    image_bgr: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
    cfg: dict[str, Any],
    rng: random.Random,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Lightweight OpenCV fallback when Albumentations is not installed."""
    img = image_bgr.copy()
    out_boxes = list(boxes)

    # Horizontal flip
    if rng.random() < float(cfg.get("horizontal_flip_p", 0.5)):
        img = cv2.flip(img, 1)
        out_boxes = [(cls_id, 1.0 - xc, yc, w, h) for cls_id, xc, yc, w, h in out_boxes]

    # Brightness & contrast jitter
    if rng.random() < float(cfg.get("brightness_contrast_p", 0.5)):
        alpha = rng.uniform(0.85, 1.15)
        beta = rng.uniform(-20, 20)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # HSV colour jitter
    if rng.random() < float(cfg.get("hue_saturation_p", 0.5)):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.25), 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.85, 1.15), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Mild Gaussian blur
    if rng.random() < float(cfg.get("blur_p", 0.15)):
        img = cv2.GaussianBlur(img, (3, 3), 0)

    return img, _clip_yolo_boxes(out_boxes)


def run_offline_augmentation(cfg: dict[str, Any]) -> int:
    """Generate augmented training images + YOLO labels, prioritising `target_classes`."""
    img_dir = resolve_path(cfg["train_images_dir"])
    lbl_dir = resolve_path(cfg["train_labels_dir"])
    out_img_dir = resolve_path(cfg.get("output_images_dir", img_dir))
    out_lbl_dir = resolve_path(cfg.get("output_labels_dir", lbl_dir))
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    np.random.seed(seed)

    variants = int(cfg.get("variants_per_image", 2))
    target_classes = {int(c) for c in cfg.get("target_classes", [])}
    max_per_class = int(cfg.get("max_augmented_per_class", 1500))

    try:
        import albumentations  # noqa: F401
        use_albu = True
        logger.info("Using Albumentations backend for offline augmentation.")
    except ImportError:
        use_albu = False
        logger.warning("Albumentations not installed; using OpenCV augmentation fallback.")

    class_counts = count_class_instances(lbl_dir)
    source_images = [p for p in list_images(img_dir) if not p.stem.startswith("aug_")]

    created = 0
    for img_path in source_images:
        lbl_path = find_label_for_image(img_path, lbl_dir)
        boxes = read_yolo_labels(lbl_path)
        if not boxes:
            continue

        present_classes = {cls_id for cls_id, *_ in boxes}
        if target_classes:
            matching = present_classes & target_classes
            if not matching:
                continue
            if all(class_counts[c] >= max_per_class for c in matching):
                continue

        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            logger.warning("Skipping unreadable image: %s", img_path)
            continue

        for idx in range(variants):
            if use_albu:
                aug_img, aug_boxes = _augment_with_albumentations(image_bgr, boxes, cfg)
            else:
                aug_img, aug_boxes = _augment_with_opencv(image_bgr, boxes, cfg, rng)

            if not aug_boxes:
                continue

            out_stem = f"aug_{idx}_{img_path.stem}"
            cv2.imwrite(str(out_img_dir / f"{out_stem}{img_path.suffix}"), aug_img)
            write_yolo_labels(out_lbl_dir / f"{out_stem}.txt", aug_boxes)
            created += 1

            for cls_id, *_ in aug_boxes:
                class_counts[cls_id] += 1

    logger.info("Created %d augmented training images in %s", created, out_img_dir)
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline YOLO dataset augmentation.")
    parser.add_argument("--config", default="configs/augment_config.yaml", help="Path to augment_config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_offline_augmentation(cfg)


if __name__ == "__main__":
    main()
