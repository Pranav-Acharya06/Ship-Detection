# models/checkpoints/

PyTorch `.pt` weight files saved by the Ultralytics trainer.

- `best.pt` — weights at the best validation mAP
- `last.pt` — weights from the final training epoch

This folder is gitignored. Back up important checkpoints externally
(e.g., cloud storage, DVC, or a model registry).
