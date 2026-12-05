"""Export trained YOLOv11 `.pt` weights to ONNX, TorchScript, or other deployment formats."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.utils.config import ensure_ultralytics_config_dir, load_yaml, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def export_model(
    config_path: str | Path = "configs/export_config.yaml",
    weights: str | Path | None = None,
    fmt: str | None = None,
    imgsz: int | None = None,
    output_dir: str | Path | None = None,
) -> Path:
    """Export `.pt` weights using Ultralytics and copy artifact to `models/exported/`."""
    ensure_ultralytics_config_dir()
    from ultralytics import YOLO

    cfg = load_yaml(config_path)
    weights_path = resolve_path(weights or cfg.get("weights", "models/checkpoints/best.pt"))
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    export_fmt = str(fmt or cfg.get("format", "onnx"))
    export_imgsz = int(imgsz or cfg.get("imgsz", 640))
    dst_dir = resolve_path(output_dir or cfg.get("output_dir", "models/exported"))
    dst_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Exporting %s to %s (imgsz=%d)...", weights_path, export_fmt, export_imgsz)
    model = YOLO(str(weights_path))
    exported_path = Path(
        model.export(
            format=export_fmt,
            imgsz=export_imgsz,
            half=bool(cfg.get("half", False)),
            dynamic=bool(cfg.get("dynamic", False)),
            simplify=bool(cfg.get("simplify", True)),
            opset=int(cfg.get("opset", 17)),
        )
    )

    final_path = dst_dir / exported_path.name
    if exported_path.resolve() != final_path.resolve():
        shutil.copy2(exported_path, final_path)

    logger.info("Exported model saved to %s", final_path)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOv11 weights to deployment format.")
    parser.add_argument("--config", default="configs/export_config.yaml")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--format", dest="fmt", default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    export_model(
        config_path=args.config,
        weights=args.weights,
        fmt=args.fmt,
        imgsz=args.imgsz,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
