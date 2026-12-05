"""File I/O, image discovery, and YOLO label parsing helpers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(directory: str | Path) -> list[Path]:
    """Return sorted image file paths inside a directory."""
    d = Path(directory)
    if not d.exists():
        return []
    return sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_label_for_image(image_path: str | Path, labels_dir: str | Path) -> Path:
    """Return the expected YOLO `.txt` label path corresponding to an image."""
    img = Path(image_path)
    return Path(labels_dir) / f"{img.stem}.txt"


def read_yolo_labels(label_path: str | Path) -> list[tuple[int, float, float, float, float]]:
    """Parse a YOLO-format label file into `(class_id, xc, yc, w, h)` tuples."""
    p = Path(label_path)
    if not p.exists():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
            boxes.append((cls_id, xc, yc, w, h))
    return boxes


def write_yolo_labels(
    label_path: str | Path,
    boxes: Iterable[tuple[int, float, float, float, float]],
) -> Path:
    """Write `(class_id, xc, yc, w, h)` tuples to a YOLO-format `.txt` file."""
    p = Path(label_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{int(cls_id)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
        for cls_id, xc, yc, w, h in boxes
    ]
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return p


def count_class_instances(labels_dir: str | Path) -> Counter[int]:
    """Count bounding-box instances per class ID across all `.txt` files in a folder."""
    counts: Counter[int] = Counter()
    d = Path(labels_dir)
    if not d.exists():
        return counts
    for label_file in sorted(d.glob("*.txt")):
        for cls_id, *_ in read_yolo_labels(label_file):
            counts[cls_id] += 1
    return counts


def parse_class_names(names_cfg: dict[int | str, str] | list[str]) -> dict[int, str]:
    """Normalise `names` from `dataset.yaml` (list or dict) into `{int: str}`."""
    if isinstance(names_cfg, list):
        return {idx: str(name) for idx, name in enumerate(names_cfg)}
    if isinstance(names_cfg, dict):
        return {int(k): str(v) for k, v in names_cfg.items()}
    raise ValueError(f"Unsupported names format: {type(names_cfg).__name__}")
