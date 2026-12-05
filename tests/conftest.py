"""Shared pytest fixtures for Ship Detection YOLOv11 tests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

# Ensure Ultralytics & Matplotlib use writable temp directories in restricted environments
_TMP_ROOT = Path(tempfile.gettempdir()) / "ship_detection_test_env"
_YOLO_TMP = _TMP_ROOT / "ultralytics"
_MPL_TMP = _TMP_ROOT / "matplotlib"
_YOLO_TMP.mkdir(parents=True, exist_ok=True)
_MPL_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_TMP))
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_TMP))


@pytest.fixture()
def synthetic_roboflow_dataset(tmp_path: Path) -> Path:
    """Create a synthetic Roboflow-style dataset (`train/` and `valid/`, no `test/`)."""
    raw_dir = tmp_path / "raw"
    class_names = ["cargoship", "cruise", "fishingboat", "passengership", "sailboat", "warship"]

    for split, count in (("train", 6), ("valid", 4)):
        img_dir = raw_dir / split / "images"
        lbl_dir = raw_dir / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            img = np.full((128, 128, 3), fill_value=(i * 30) % 255, dtype=np.uint8)
            img_path = img_dir / f"{split}_{i}.jpg"
            cv2.imwrite(str(img_path), img)

            cls_id = i % len(class_names)
            lbl_path = lbl_dir / f"{split}_{i}.txt"
            lbl_path.write_text(f"{cls_id} 0.5 0.5 0.3 0.2\n", encoding="utf-8")

    data_yaml = {
        "train": "../train/images",
        "val": "../valid/images",
        "nc": len(class_names),
        "names": class_names,
    }
    (raw_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return raw_dir
