# src/

All production Python source code for the project.

## Submodules

| Folder | Responsibility |
|--------|---------------|
| `preprocessing/` | Data cleaning, resizing, augmentation, and dataset splitting |
| `training/` | Model training entry points and training utilities |
| `inference/` | Image and video inference scripts |
| `evaluation/` | Metric computation, visualisation, and benchmarking |
| `utils/` | Shared helper functions (I/O, logging, config loading, etc.) |

## Conventions
- Each submodule has its own `__init__.py`.
- Keep functions small and well-documented.
- Prefer config-driven behaviour over hardcoded values — load from `configs/`.
