"""Resize images to a target resolution while preserving normalised YOLO labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.utils.config import resolve_path
from src.utils.io_utils import list_images
from src.utils.logger import get_logger

logger = get_logger(__name__)


def resize_images_in_dir(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    size: int = 640,
) -> int:
    """Resize all images in `input_dir` to `(size, size)`.

    Because YOLO annotations are normalised `[0, 1]` relative to image dimensions,
    direct resizing keeps existing `.txt` bounding-box coordinates valid.
    """
    src = resolve_path(input_dir)
    dst = resolve_path(output_dir) if output_dir else src
    dst.mkdir(parents=True, exist_ok=True)

    images = list_images(src)
    processed = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning("Skipping unreadable image: %s", img_path)
            continue
        if img.shape[1] != size or img.shape[0] != size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(dst / img_path.name), img)
        processed += 1

    logger.info("Resized %d images to %dx%d in %s", processed, size, size, dst)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Resize dataset images to target square size.")
    parser.add_argument("--input-dir", required=True, help="Directory of input images")
    parser.add_argument("--output-dir", default=None, help="Output directory (defaults to in-place)")
    parser.add_argument("--size", type=int, default=640, help="Target width and height in pixels")
    args = parser.parse_args()

    resize_images_in_dir(args.input_dir, args.output_dir, size=args.size)


if __name__ == "__main__":
    main()
