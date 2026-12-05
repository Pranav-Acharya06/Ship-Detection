"""Unit tests for `src/utils/` and repository YAML configs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.utils.config import (
    get_project_root,
    load_yaml,
    prepare_runtime_dataset_yaml,
    save_yaml,
)
from src.utils.io_utils import (
    count_class_instances,
    list_images,
    parse_class_names,
    read_yolo_labels,
    write_yolo_labels,
)
from src.utils.metrics import compute_f1
from src.utils.visualize import bgr_to_rgb, draw_yolo_boxes


def test_repo_configs_are_valid() -> None:
    dataset_cfg = load_yaml("configs/dataset.yaml")
    assert dataset_cfg["nc"] == 6
    assert parse_class_names(dataset_cfg["names"])[0] == "cargoship"
    assert parse_class_names(dataset_cfg["names"])[5] == "warship"

    train_cfg = load_yaml("configs/train_config.yaml")
    assert train_cfg["imgsz"] == 640
    assert train_cfg["model"].startswith("yolo11")

    inf_cfg = load_yaml("configs/inference_config.yaml")
    assert inf_cfg["weights"] == "models/checkpoints/best.pt"

    exp_cfg = load_yaml("configs/export_config.yaml")
    assert exp_cfg["format"] == "onnx"

    aug_cfg = load_yaml("configs/augment_config.yaml")
    assert aug_cfg["target_classes"] == [1, 3, 4]


def test_prepare_runtime_dataset_yaml_resolves_absolute_path() -> None:
    resolved_yaml = prepare_runtime_dataset_yaml("configs/dataset.yaml")
    assert resolved_yaml.exists()
    data = load_yaml(resolved_yaml)
    assert Path(data["path"]).is_absolute()
    assert Path(data["path"]) == (get_project_root() / "datasets" / "final").resolve()


def test_yolo_label_roundtrip_and_counts(tmp_path: Path) -> None:
    lbl_file = tmp_path / "sample.txt"
    boxes = [(0, 0.5, 0.5, 0.25, 0.4), (4, 0.2, 0.3, 0.1, 0.1)]
    write_yolo_labels(lbl_file, boxes)

    parsed = read_yolo_labels(lbl_file)
    assert len(parsed) == 2
    assert parsed[0][0] == 0
    assert parsed[1][0] == 4

    counts = count_class_instances(tmp_path)
    assert counts[0] == 1
    assert counts[4] == 1


def test_save_and_load_yaml_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "cfg.yaml"
    save_yaml({"epochs": 50, "names": ["a", "b"]}, target)
    loaded = load_yaml(target)
    assert loaded == {"epochs": 50, "names": ["a", "b"]}


def test_visualize_and_metrics_helpers(tmp_path: Path) -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :, 0] = 255  # pure blue in BGR
    rgb = bgr_to_rgb(img)
    assert rgb[0, 0].tolist() == [0, 0, 255]

    drawn = draw_yolo_boxes(img, [(1, 0.5, 0.5, 0.4, 0.4)], {1: "cruise"})
    assert drawn.shape == img.shape

    assert compute_f1(0.0, 0.0) == 0.0
    assert round(compute_f1(0.8, 0.8), 4) == 0.8
    assert list_images(tmp_path / "nonexistent") == []
