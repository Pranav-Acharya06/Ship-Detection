"""Standalone metric calculation and formatting helpers."""

from __future__ import annotations

from typing import Any


def compute_f1(precision: float, recall: float) -> float:
    """Compute F1 score safely from precision and recall."""
    denom = precision + recall
    if denom <= 0.0:
        return 0.0
    return 2.0 * (precision * recall) / denom


def extract_ultralytics_metrics(val_results: Any, class_names: dict[int, str] | None = None) -> dict[str, Any]:
    """Extract overall and per-class detection metrics from Ultralytics `model.val()` output."""
    box = val_results.box
    precision = float(box.mp)
    recall = float(box.mr)
    map50 = float(box.map50)
    map50_95 = float(box.map)

    summary: dict[str, Any] = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(compute_f1(precision, recall), 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "per_class": {},
    }

    names = class_names or getattr(val_results, "names", {}) or {}
    ap_class_index = getattr(box, "ap_class_index", [])
    p_arr = getattr(box, "p", [])
    r_arr = getattr(box, "r", [])
    ap50_arr = getattr(box, "ap50", [])
    ap_arr = getattr(box, "ap", [])

    for i, cls_idx in enumerate(ap_class_index):
        cls_id = int(cls_idx)
        cls_name = names.get(cls_id, str(cls_id))
        p_val = float(p_arr[i]) if i < len(p_arr) else 0.0
        r_val = float(r_arr[i]) if i < len(r_arr) else 0.0
        summary["per_class"][cls_name] = {
            "class_id": cls_id,
            "precision": round(p_val, 4),
            "recall": round(r_val, 4),
            "f1": round(compute_f1(p_val, r_val), 4),
            "mAP50": round(float(ap50_arr[i]), 4) if i < len(ap50_arr) else 0.0,
            "mAP50_95": round(float(ap_arr[i]), 4) if i < len(ap_arr) else 0.0,
        }

    return summary
