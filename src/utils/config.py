"""Configuration loading, path resolution, and device selection helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import tempfile
import yaml


def ensure_ultralytics_config_dir() -> None:
    """Ensure `YOLO_CONFIG_DIR` points to a writable directory before importing Ultralytics."""
    if os.environ.get("YOLO_CONFIG_DIR"):
        return
    # Probe default APPDATA (Windows) or HOME/.config (POSIX); fall back to temp dir if non-writable
    base = Path(os.environ.get("APPDATA") or (Path.home() / ".config"))
    probe_dir = base / "Ultralytics"
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        test_file = probe_dir / ".write_test"
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink(missing_ok=True)
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "ship_detection_ultralytics"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(fallback)


def get_project_root() -> Path:
    """Return the repository root directory (parent of `src/`)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path_value: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    base = root if root is not None else get_project_root()
    return (base / p).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return a dictionary."""
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {resolved}, got {type(data).__name__}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to a YAML file, creating parent directories if needed."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return resolved


def resolve_device(device: Any = "auto") -> str | int:
    """Resolve 'auto' to GPU 0 when CUDA is available, otherwise 'cpu'."""
    if device is None or str(device).lower() == "auto":
        try:
            import torch

            return 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return device


def prepare_runtime_dataset_yaml(dataset_yaml_path: str | Path) -> Path:
    """Create a temporary dataset YAML with an absolute `path` for Ultralytics.

    Ultralytics resolves relative `path` entries against its global `datasets_dir`
    setting rather than the repository root. Writing a resolved copy ensures
    training and validation work reliably from any working directory.
    """
    cfg = load_yaml(dataset_yaml_path)
    root = get_project_root()
    raw_path = cfg.get("path")
    if raw_path:
        cfg["path"] = str(resolve_path(raw_path, root=root))
    else:
        cfg["path"] = str(resolve_path(dataset_yaml_path, root=root).parent)

    tmp_dir = Path(tempfile.gettempdir()) / "ship_detection_yolov11"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / "resolved_dataset.yaml"
    save_yaml(cfg, out_path)
    return out_path
