"""Smoke tests for training, evaluation, inference, export, and unified CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.evaluation.evaluate import evaluate_model
from src.inference.export_model import export_model
from src.inference.predict_image import predict_images
from src.training.train import train_model
from src.utils.config import get_project_root, save_yaml


class _FakeTensorScalar:
    def __init__(self, val: float) -> None:
        self._val = val

    def item(self) -> float:
        return self._val


class _FakeTensor1D:
    def __init__(self, vals: list[float]) -> None:
        self._vals = vals

    def tolist(self) -> list[float]:
        return self._vals


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
        self.cls = _FakeTensorScalar(cls_id)
        self.conf = _FakeTensorScalar(conf)
        self.xyxy = [_FakeTensor1D(xyxy)]


class _FakeYOLO:
    """Minimal mock of `ultralytics.YOLO` for fast offline unit tests."""

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.names = {0: "cargoship", 4: "sailboat"}

    def train(self, **kwargs) -> SimpleNamespace:
        project = Path(kwargs["project"])
        name = kwargs["name"]
        w_dir = project / name / "weights"
        w_dir.mkdir(parents=True, exist_ok=True)
        (w_dir / "best.pt").write_bytes(b"fake-best")
        (w_dir / "last.pt").write_bytes(b"fake-last")
        return SimpleNamespace(save_dir=str(project / name))

    def val(self, **kwargs) -> SimpleNamespace:
        box = SimpleNamespace(
            mp=0.91,
            mr=0.87,
            map50=0.92,
            map=0.74,
            ap_class_index=[0, 4],
            p=[0.93, 0.89],
            r=[0.90, 0.84],
            ap50=[0.94, 0.90],
            ap=[0.76, 0.72],
        )
        return SimpleNamespace(box=box, names=self.names)

    def predict(self, **kwargs):
        src = Path(kwargs["source"])
        img_file = src / "test.jpg" if src.is_dir() else src
        res = SimpleNamespace(
            path=str(img_file),
            names=self.names,
            boxes=[_FakeBox(4, 0.88, [10.0, 20.0, 50.0, 60.0])],
        )
        return iter([res])

    def export(self, **kwargs) -> str:
        out = Path(self.weights).with_suffix(".onnx")
        out.write_bytes(b"fake-onnx")
        return str(out)


def test_train_eval_predict_export_smoke(tmp_path: Path) -> None:
    weights_dir = tmp_path / "checkpoints"
    weights_dir.mkdir()
    train_cfg_path = tmp_path / "train_config.yaml"
    save_yaml(
        {
            "model": "yolo11n.pt",
            "data": "configs/dataset.yaml",
            "epochs": 1,
            "batch": 2,
            "imgsz": 64,
            "device": "cpu",
            "project": str(weights_dir),
            "name": "smoke_run",
            "copy_best_to_root": True,
        },
        train_cfg_path,
    )

    sample_img_dir = tmp_path / "samples"
    sample_img_dir.mkdir()
    (sample_img_dir / "test.jpg").write_bytes(b"fake-jpg")

    inf_cfg_path = tmp_path / "inference_config.yaml"
    save_yaml(
        {
            "weights": str(weights_dir / "best.pt"),
            "source": str(sample_img_dir),
            "project": str(tmp_path / "predictions"),
            "name": "smoke_pred",
            "device": "cpu",
        },
        inf_cfg_path,
    )

    exp_cfg_path = tmp_path / "export_config.yaml"
    save_yaml(
        {
            "weights": str(weights_dir / "best.pt"),
            "format": "onnx",
            "imgsz": 64,
            "output_dir": str(tmp_path / "exported"),
        },
        exp_cfg_path,
    )

    with patch("ultralytics.YOLO", _FakeYOLO):
        best_pt = train_model(config_path=train_cfg_path)
        assert best_pt.exists()
        assert (weights_dir / "best.pt").exists()
        assert (weights_dir / "last.pt").exists()

        metrics_dir = tmp_path / "metrics"
        summary = evaluate_model(
            weights=weights_dir / "best.pt",
            dataset_yaml="configs/dataset.yaml",
            split="val",
            device="cpu",
            output_dir=metrics_dir,
        )
        assert summary["mAP50"] == 0.92
        assert (metrics_dir / "evaluation_val.json").exists()
        assert (metrics_dir / "per_class_val.csv").exists()

        detections = predict_images(config_path=inf_cfg_path)
        assert len(detections) == 1
        assert detections[0]["detections"][0]["class_name"] == "sailboat"
        pred_json = tmp_path / "predictions" / "smoke_pred" / "detections.json"
        assert json.loads(pred_json.read_text(encoding="utf-8")) == detections

        exported = export_model(config_path=exp_cfg_path)
        assert exported.exists()
        assert exported.suffix == ".onnx"


def test_run_pipeline_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(get_project_root() / "scripts" / "run_pipeline.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--stage" in proc.stdout
