# notebooks/

Chronological Colab notebooks documenting the evolution of the project.
For reproducible production runs, use the modular pipeline in `src/` and `scripts/run_pipeline.py`.

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_initial_seaships7000.ipynb` | Initial baseline on `Seaships7000` (6 fine-grained classes, `yolo11n`, 0.986 mAP@50) |
| `02_core_training_ship10k.ipynb` | Transition to generalised 6-class `ship-avafs` v3 (10k images), 25% val->test split, `yolo11m` with `mosaic`/`mixup`/`scale`/`fliplr` (API key redacted) |
| `03_final_yolov11_pipeline.ipynb` | Final documented Colab workflow with Roboflow download, class count inspection, `yolo11n` training, and test image inference |

## Notes
- `.ipynb_checkpoints/` is gitignored.
- Never hardcode `ROBOFLOW_API_KEY` inside notebooks; use Colab Secrets or environment variables.
