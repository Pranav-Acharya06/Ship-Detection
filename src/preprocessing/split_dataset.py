"""Organise raw Roboflow/YOLO datasets into `datasets/final/` train/val/test splits."""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path

from src.utils.config import load_yaml, resolve_path, save_yaml
from src.utils.io_utils import find_label_for_image, list_images
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _detect_split_dirs(raw_dir: Path) -> dict[str, tuple[Path, Path]]:
    """Detect Roboflow (`split/{images,labels}`) or Ultralytics (`{images,labels}/split`) layouts."""
    splits: dict[str, tuple[Path, Path]] = {}

    # Layout A: Roboflow standard -> raw_dir/{train, valid|val, test}/{images, labels}
    candidates = {
        "train": ["train"],
        "val": ["val", "valid"],
        "test": ["test"],
    }
    for canonical, folder_names in candidates.items():
        for name in folder_names:
            img_dir = raw_dir / name / "images"
            lbl_dir = raw_dir / name / "labels"
            if img_dir.exists():
                splits[canonical] = (img_dir, lbl_dir)
                break

    if splits:
        return splits

    # Layout B: Ultralytics standard -> raw_dir/images/{train, val|valid, test}
    for canonical, folder_names in candidates.items():
        for name in folder_names:
            img_dir = raw_dir / "images" / name
            lbl_dir = raw_dir / "labels" / name
            if img_dir.exists():
                splits[canonical] = (img_dir, lbl_dir)
                break

    return splits


def _copy_split_items(
    image_paths: list[Path],
    src_labels_dir: Path,
    dst_images_dir: Path,
    dst_labels_dir: Path,
) -> int:
    """Copy image and matching YOLO label files to destination split directories."""
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_labels_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for img_path in image_paths:
        shutil.copy2(img_path, dst_images_dir / img_path.name)
        lbl_path = find_label_for_image(img_path, src_labels_dir)
        if lbl_path.exists():
            shutil.copy2(lbl_path, dst_labels_dir / lbl_path.name)
        copied += 1
    return copied


def _maybe_extract_raw_zip(raw_dir: Path) -> Path:
    """If `raw_dir` has no split folders yet but contains a `.zip`, extract it in place."""
    if _detect_split_dirs(raw_dir):
        return raw_dir

    zips = sorted(raw_dir.glob("*.zip"))
    if zips:
        logger.info("Found archive %s in %s — extracting...", zips[0].name, raw_dir)
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(raw_dir)
        return raw_dir

    # Also handle a single nested directory (e.g. datasets/raw/ship-3/)
    subdirs = [d for d in raw_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    for sub in subdirs:
        if _detect_split_dirs(sub):
            return sub

    return raw_dir


def prepare_dataset_splits(
    raw_dir: str | Path = "datasets/raw",
    final_dir: str | Path = "datasets/final",
    val_ratio_from_train: float = 0.2,
    test_ratio_from_val: float = 0.25,
    seed: int = 42,
    clean: bool = True,
    dataset_yaml_path: str | Path | None = "configs/dataset.yaml",
) -> dict[str, int]:
    """Build canonical `datasets/final/{images,labels}/{train,val,test}` splits.

    Matches the notebook workflow:
    - If `test` is absent (e.g., Roboflow `ship-avafs` v3 with 8k train / 2k valid),
      reserves `test_ratio_from_val` (default 25% -> 500 images) from `val` for `test`.
    - If `val` is absent (e.g., `Seaships7000`), reserves `val_ratio_from_train`
      (default 20%) from `train` for `val`.
    """
    src_root = _maybe_extract_raw_zip(resolve_path(raw_dir))
    dst_root = resolve_path(final_dir)

    detected = _detect_split_dirs(src_root)
    if "train" not in detected:
        raise FileNotFoundError(
            f"Could not find a `train/images` or `images/train` directory under {src_root}."
        )

    if clean and dst_root.exists():
        shutil.rmtree(dst_root)

    rng = random.Random(seed)
    counts: dict[str, int] = {}

    train_imgs = list_images(detected["train"][0])
    train_lbl_dir = detected["train"][1]

    if "val" in detected:
        val_imgs = list_images(detected["val"][0])
        val_lbl_dir = detected["val"][1]
    else:
        shuffled = train_imgs[:]
        rng.shuffle(shuffled)
        n_val = int(val_ratio_from_train * len(shuffled))
        val_imgs = shuffled[:n_val]
        train_imgs = shuffled[n_val:]
        val_lbl_dir = train_lbl_dir
        logger.info("No val split found; carved %d images from train.", len(val_imgs))

    if "test" in detected:
        test_imgs = list_images(detected["test"][0])
        test_lbl_dir = detected["test"][1]
    else:
        shuffled_val = val_imgs[:]
        rng.shuffle(shuffled_val)
        n_test = int(test_ratio_from_val * len(shuffled_val))
        test_imgs = shuffled_val[:n_test]
        val_imgs = shuffled_val[n_test:]
        test_lbl_dir = val_lbl_dir
        logger.info("No test split found; carved %d images from val.", len(test_imgs))

    split_plan = [
        ("train", train_imgs, train_lbl_dir),
        ("val", val_imgs, val_lbl_dir),
        ("test", test_imgs, test_lbl_dir),
    ]

    for split_name, imgs, lbl_dir in split_plan:
        n_copied = _copy_split_items(
            imgs,
            lbl_dir,
            dst_root / "images" / split_name,
            dst_root / "labels" / split_name,
        )
        counts[split_name] = n_copied
        logger.info("Prepared %-5s split: %d images", split_name, n_copied)

    # Sync class metadata from raw data.yaml if present and dataset_yaml_path is provided
    raw_yaml = src_root / "data.yaml"
    if raw_yaml.exists() and dataset_yaml_path is not None:
        raw_meta = load_yaml(raw_yaml)
        if "nc" in raw_meta and "names" in raw_meta:
            names = raw_meta["names"]
            if isinstance(names, list):
                names_dict = {idx: name for idx, name in enumerate(names)}
            else:
                names_dict = {int(k): v for k, v in names.items()}
            target_cfg = {
                "path": str(final_dir).replace("\\", "/"),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": int(raw_meta["nc"]),
                "names": names_dict,
            }
            save_yaml(target_cfg, dataset_yaml_path)
            logger.info("Synchronised %s with %d classes from %s", dataset_yaml_path, target_cfg["nc"], raw_yaml)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val/test YOLO splits in datasets/final/.")
    parser.add_argument("--raw-dir", default="datasets/raw", help="Source raw dataset directory")
    parser.add_argument("--final-dir", default="datasets/final", help="Output final dataset directory")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Val split ratio if val is missing")
    parser.add_argument("--test-ratio", type=float, default=0.25, help="Test split ratio carved from val if test is missing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splitting")
    parser.add_argument("--no-clean", action="store_true", help="Keep existing files in final-dir")
    parser.add_argument("--dataset-yaml", default="configs/dataset.yaml", help="Dataset YAML to sync classes into")
    args = parser.parse_args()

    prepare_dataset_splits(
        raw_dir=args.raw_dir,
        final_dir=args.final_dir,
        val_ratio_from_train=args.val_ratio,
        test_ratio_from_val=args.test_ratio,
        seed=args.seed,
        clean=not args.no_clean,
        dataset_yaml_path=args.dataset_yaml,
    )


if __name__ == "__main__":
    main()
