# Installation Guide

## Prerequisites
- Python 3.10+
- Node.js 18+
- Git

## Backend Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train_models.py
python src/generate_task1_cnn_results.py
python backend/app.py
```

## Frontend Setup
```bash
cd frontend
npm install
VITE_API_URL=http://localhost:5001 npm run dev
```

## Demo Mode
The repository is designed to run in demo mode using sample datasets and generated outputs. Set `DEMO_MODE=true` in `.env`.
