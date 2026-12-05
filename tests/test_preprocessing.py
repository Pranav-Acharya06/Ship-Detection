"""Unit tests for `src/preprocessing/` modules."""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.augment import run_offline_augmentation
from src.preprocessing.download_dataset import extract_zip_dataset
from src.preprocessing.resize import resize_images_in_dir
from src.preprocessing.split_dataset import prepare_dataset_splits
from src.preprocessing.visualize_annotations import save_annotation_grid, summarize_dataset
from src.utils.config import load_yaml, save_yaml
from src.utils.io_utils import list_images, read_yolo_labels


def test_split_dataset_carves_test_from_valid(synthetic_roboflow_dataset: Path, tmp_path: Path) -> None:
    final_dir = tmp_path / "final"
    out_yaml = tmp_path / "dataset.yaml"

    counts = prepare_dataset_splits(
        raw_dir=synthetic_roboflow_dataset,
        final_dir=final_dir,
        test_ratio_from_val=0.25,
        seed=42,
        dataset_yaml_path=out_yaml,
    )

    assert counts == {"train": 6, "val": 3, "test": 1}
    assert len(list_images(final_dir / "images" / "train")) == 6
    assert len(list_images(final_dir / "images" / "val")) == 3
    assert len(list_images(final_dir / "images" / "test")) == 1
    assert (final_dir / "labels" / "test").exists()

    synced = load_yaml(out_yaml)
    assert synced["nc"] == 6
    assert synced["names"][1] == "cruise"


def test_extract_zip_and_prepare(synthetic_roboflow_dataset: Path, tmp_path: Path) -> None:
    zip_path = tmp_path / "ship_data.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for file_path in synthetic_roboflow_dataset.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(synthetic_roboflow_dataset))

    extracted_raw = tmp_path / "extracted_raw"
    extract_zip_dataset(zip_path, extracted_raw, clean=True)

    final_dir = tmp_path / "final_from_zip"
    counts = prepare_dataset_splits(
        raw_dir=extracted_raw,
        final_dir=final_dir,
        dataset_yaml_path=None,
    )
    assert counts["train"] == 6
    assert counts["val"] + counts["test"] == 4


def test_offline_augmentation_targets_minority_classes(synthetic_roboflow_dataset: Path, tmp_path: Path) -> None:
    final_dir = tmp_path / "final"
    prepare_dataset_splits(
        raw_dir=synthetic_roboflow_dataset,
        final_dir=final_dir,
        dataset_yaml_path=None,
    )

    train_img_dir = final_dir / "images" / "train"
    train_lbl_dir = final_dir / "labels" / "train"
    before_count = len(list_images(train_img_dir))

    cfg = {
        "train_images_dir": str(train_img_dir),
        "train_labels_dir": str(train_lbl_dir),
        "output_images_dir": str(train_img_dir),
        "output_labels_dir": str(train_lbl_dir),
        "seed": 42,
        "variants_per_image": 2,
        "target_classes": [1, 3, 4],
        "max_augmented_per_class": 50,
        "horizontal_flip_p": 1.0,
        "brightness_contrast_p": 1.0,
        "hue_saturation_p": 1.0,
        "blur_p": 0.5,
    }
    created = run_offline_augmentation(cfg)
    assert created > 0
    assert len(list_images(train_img_dir)) == before_count + created

    aug_labels = sorted(train_lbl_dir.glob("aug_*.txt"))
    assert len(aug_labels) == created
    for lbl in aug_labels:
        boxes = read_yolo_labels(lbl)
        assert len(boxes) > 0
        for _, xc, yc, w, h in boxes:
            assert 0.0 <= xc <= 1.0
            assert 0.0 <= yc <= 1.0
            assert 0.0 < w <= 1.0
            assert 0.0 < h <= 1.0


def test_resize_and_eda_preview(synthetic_roboflow_dataset: Path, tmp_path: Path) -> None:
    final_dir = tmp_path / "final"
    out_yaml = tmp_path / "dataset.yaml"
    prepare_dataset_splits(
        raw_dir=synthetic_roboflow_dataset,
        final_dir=final_dir,
        dataset_yaml_path=out_yaml,
    )

    # Fix absolute path in out_yaml for summary helper
    cfg = load_yaml(out_yaml)
    cfg["path"] = str(final_dir)
    save_yaml(cfg, out_yaml)

    resized_count = resize_images_in_dir(final_dir / "images" / "test", size=64)
    assert resized_count == 1
    test_img = list_images(final_dir / "images" / "test")[0]
    arr = cv2.imread(str(test_img))
    assert isinstance(arr, np.ndarray)
    assert arr.shape[:2] == (64, 64)

    summary = summarize_dataset(out_yaml)
    assert summary["train"]["_total_images"] == 6

    preview = save_annotation_grid(
        dataset_yaml=out_yaml,
        split="train",
        num_samples=4,
        output_path=tmp_path / "preview.png",
    )
    assert preview is not None and preview.exists()
