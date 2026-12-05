"""Visualisation helpers for bounding boxes, grids, and colour conversions."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

# Distinct BGR colours for up to 10 vessel classes
_PALETTE_BGR = [
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
]


def draw_yolo_boxes(
    image_bgr: np.ndarray,
    boxes: Sequence[tuple[int, float, float, float, float]],
    class_names: dict[int, str] | None = None,
) -> np.ndarray:
    """Draw normalised YOLO boxes `(cls, xc, yc, w, h)` onto a BGR image copy."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]

    for cls_id, xc, yc, bw, bh in boxes:
        x1 = max(0, int((xc - bw / 2.0) * w))
        y1 = max(0, int((yc - bh / 2.0) * h))
        x2 = min(w - 1, int((xc + bw / 2.0) * w))
        y2 = min(h - 1, int((yc + bh / 2.0) * h))

        color = _PALETTE_BGR[int(cls_id) % len(_PALETTE_BGR)]
        label = class_names.get(int(cls_id), str(cls_id)) if class_names else str(cls_id)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty1 = max(0, y1 - th - 6)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 6, ty1 + th + 6), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image array to RGB (fixes notebook matplotlib colour swap)."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def save_image(image_bgr: np.ndarray, output_path: str | Path) -> Path:
    """Save a BGR image to disk, creating parent directories if needed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), image_bgr):
        raise IOError(f"Failed to write image to {out}")
    return out
