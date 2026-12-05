"""Download or extract the Roboflow Ship Detection dataset into `datasets/raw/`."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_WORKSPACE = "ship-8qmp3"
DEFAULT_PROJECT = "ship-avafs"
DEFAULT_VERSION = 3
DEFAULT_FORMAT = "yolov11"


def extract_zip_dataset(zip_path: str | Path, output_dir: str | Path, clean: bool = False) -> Path:
    """Extract a Roboflow/YOLO zip archive into `output_dir`."""
    src_zip = resolve_path(zip_path)
    dst_dir = resolve_path(output_dir)

    if not src_zip.exists():
        raise FileNotFoundError(f"Dataset archive not found: {src_zip}")

    if clean and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Extracting %s -> %s", src_zip, dst_dir)
    with zipfile.ZipFile(src_zip, "r") as zf:
        zf.extractall(dst_dir)
    logger.info("Extraction complete.")
    return dst_dir


def download_roboflow_dataset(
    output_dir: str | Path = "datasets/raw",
    api_key: str | None = None,
    workspace: str = DEFAULT_WORKSPACE,
    project_name: str = DEFAULT_PROJECT,
    version: int = DEFAULT_VERSION,
    dataset_format: str = DEFAULT_FORMAT,
) -> Path:
    """Download a YOLO dataset from Roboflow using an API key from arg or `ROBOFLOW_API_KEY`."""
    key = api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise ValueError(
            "Roboflow API key not provided. Set ROBOFLOW_API_KEY environment variable "
            "or pass --api-key, or place a downloaded .zip in datasets/raw/ and use --zip."
        )

    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise ImportError(
            "The 'roboflow' package is required for downloading. Install it via: pip install roboflow"
        ) from exc

    dst_dir = resolve_path(output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Connecting to Roboflow (%s/%s v%s)...", workspace, project_name, version)
    rf = Roboflow(api_key=key)
    project = rf.workspace(workspace).project(project_name)
    dataset = project.version(version).download(dataset_format, location=str(dst_dir))
    logger.info("Dataset downloaded to %s", dataset.location)
    return Path(dataset.location)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download or extract the Ship Detection dataset.")
    parser.add_argument("--output-dir", default="datasets/raw", help="Destination directory (default: datasets/raw)")
    parser.add_argument("--zip", dest="zip_path", default=None, help="Path to an existing dataset .zip file")
    parser.add_argument("--clean", action="store_true", help="Remove existing destination directory before extracting")
    parser.add_argument("--api-key", default=None, help="Roboflow API key (defaults to ROBOFLOW_API_KEY env var)")
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--version", type=int, default=DEFAULT_VERSION)
    parser.add_argument("--format", default=DEFAULT_FORMAT)
    args = parser.parse_args()

    if args.zip_path:
        extract_zip_dataset(args.zip_path, args.output_dir, clean=args.clean)
    else:
        download_roboflow_dataset(
            output_dir=args.output_dir,
            api_key=args.api_key,
            workspace=args.workspace,
            project_name=args.project,
            version=args.version,
            dataset_format=args.format,
        )


if __name__ == "__main__":
    main()
