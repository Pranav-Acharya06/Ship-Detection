# src/evaluation/

Scripts for evaluating model performance and benchmarking inference speed.

## Implemented Scripts

| Script | Purpose |
|--------|---------|
| `evaluate.py` | Run Ultralytics validation on `val` or `test` and save JSON/CSV metrics + plots |
| `benchmark.py` | Measure inference latency (avg/p95 ms) and throughput (FPS) for `.pt` or `.onnx` models |

## Usage
```bash
python -m src.evaluation.evaluate --weights models/checkpoints/best.pt --split test
python -m src.evaluation.benchmark --weights models/checkpoints/best.pt
```
