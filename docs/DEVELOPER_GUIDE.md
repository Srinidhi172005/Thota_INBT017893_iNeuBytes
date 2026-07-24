# Developer Guide

## Code Organization
- `src/`: ML, DL, preprocessing, and output generation code.
- `backend/`: Flask API prototype.
- `frontend/`: React + Vite prototype UI.
- `tests/`: API tests.
- `tasks/`: task-specific documentation.
- `outputs/`: generated demo/sample/simulated outputs.

## Development Commands
```bash
python src/train_models.py
python src/generate_task1_cnn_results.py
pytest
cd frontend && npm run build
```

## Adding Real Experiments
1. Replace sample datasets in `sample_data/` or `data/`.
2. Run training scripts.
3. Update reports with real run metadata.
4. Clearly label which outputs are real and which remain simulated.
