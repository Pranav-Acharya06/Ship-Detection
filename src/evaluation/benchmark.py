"""Benchmark inference latency and FPS for `.pt` or `.onnx` Ship Detection models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.config import ensure_ultralytics_config_dir, resolve_device, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def benchmark_model(
    weights: str | Path = "models/checkpoints/best.pt",
    imgsz: int = 640,
    warmup: int = 5,
    runs: int = 30,
    device: str | int = "auto",
    output_path: str | Path = "outputs/metrics/benchmark.json",
) -> dict[str, Any]:
    """Measure average inference latency (ms) and throughput (FPS) on synthetic inputs."""
    weights_path = resolve_path(weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Model file not found: {weights_path}")

    dummy_img = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    latencies_ms: list[float] = []

    if weights_path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        session = ort.InferenceSession(str(weights_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        blob = dummy_img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        for _ in range(warmup):
            session.run(None, {input_name: blob})
        for _ in range(runs):
            t0 = time.perf_counter()
            session.run(None, {input_name: blob})
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        backend = "onnxruntime"
    else:
        ensure_ultralytics_config_dir()
        from ultralytics import YOLO

        resolved_dev = resolve_device(device)
        model = YOLO(str(weights_path))
        for _ in range(warmup):
            model.predict(source=dummy_img, imgsz=imgsz, device=resolved_dev, verbose=False)
        for _ in range(runs):
            t0 = time.perf_counter()
            model.predict(source=dummy_img, imgsz=imgsz, device=resolved_dev, verbose=False)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        backend = f"ultralytics ({resolved_dev})"

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    report = {
        "weights": str(weights_path),
        "backend": backend,
        "imgsz": imgsz,
        "runs": runs,
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(fps, 2),
    }

    out = resolve_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Benchmark (%s): %.2f ms/img (%.2f FPS)", backend, avg_ms, fps)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ship Detection model latency/FPS.")
    parser.add_argument("--weights", default="models/checkpoints/best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="outputs/metrics/benchmark.json")
    args = parser.parse_args()

    benchmark_model(
        weights=args.weights,
        imgsz=args.imgsz,
        warmup=args.warmup,
        runs=args.runs,
        device=args.device,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
