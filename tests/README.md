# tests/

Unit and integration tests for the `src/` codebase.

## Structure
```
tests/
├── test_preprocessing.py   # Tests for data loading and preprocessing helpers
├── test_utils.py           # Tests for utility functions
├── test_inference.py       # Smoke tests for the inference pipeline
└── conftest.py             # Shared pytest fixtures
```

## Running Tests
```bash
pytest tests/ -v
```

## Notes
- Tests should be fast and not depend on GPU or full datasets.
- Use `datasets/sample_images/` for any fixture images.
- Aim for ≥ 80% coverage on `src/utils/` and `src/preprocessing/`.
