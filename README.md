# Internship AI Demo Repository

Complete transparent demonstration repository covering:

- **Task 1:** Computer Vision using CNN models
- **Task 2:** Sentiment Analysis using ML and DL
- **Major Project:** Full-stack Sentiment Analysis Web App prototype

## Transparency Notice
This repository is for learning and portfolio demonstration. Generated outputs are clearly labeled as **Demo**, **Prototype**, **Sample**, **Mock**, or **Simulated**. Simulated metrics and sample reports are not actual experimental claims. See [Transparency Notice](docs/TRANSPARENCY_NOTICE.md).

## Repository Highlights
- Python source code for ML, DL, CNN, preprocessing, and output generation
- Flask REST API prototype
- React + Vite frontend prototype
- Task-specific READMEs
- Architecture and flow diagrams
- GitHub-ready result images
- Sample datasets, CSV, JSON, XLSX, PDF, logs, screenshots, and API responses
- Postman collection
- Docker and Docker Compose support
- GitHub Actions CI
- Professional documentation set

## GitHub Result Images
- `outputs/github_result_images/task_1_cnn_results.png`
- `outputs/github_result_images/task_1_cnn_deliverables.png`
- `outputs/github_result_images/task_2_part_a_results.png`
- `outputs/github_result_images/task_2_part_b_results.png`
- `outputs/github_result_images/final_model_comparison_results.png`
- `outputs/github_result_images/major_project_results.png`
- `outputs/github_result_images/deliverables_status_results.png`

## Folder Structure
```text
backend/              Flask API prototype
config/               Demo configuration
data/                 Small sample sentiment dataset
deployment/           Render, Railway, and Docker files
diagrams/             Architecture and flow diagrams
docs/                 Installation, usage, testing, deployment, FAQ, limitations
frontend/             React + Vite frontend prototype
logs/                 Sample logs
outputs/              Demo/sample/simulated outputs
postman/              API collection
sample_data/          Sample CSV and JSON datasets
screenshots/          Demo screenshot placeholders
src/                  ML/CNN/API support source code
tasks/                Task-specific documentation folders
tests/                Backend API tests
```

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train_models.py
python src/generate_task1_cnn_results.py
python backend/app.py
```

Frontend:
```bash
cd frontend
npm install
VITE_API_URL=http://localhost:5001 npm run dev
```

## Documentation
- [Installation Guide](docs/INSTALLATION.md)
- [User Guide](docs/USER_GUIDE.md)
- [Developer Guide](docs/DEVELOPER_GUIDE.md)
- [Architecture Guide](docs/ARCHITECTURE_GUIDE.md)
- [Testing Guide](docs/TESTING_GUIDE.md)
- [Deployment Guide](docs/DEPLOYMENT_GUIDE.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [FAQ](docs/FAQ.md)
- [Future Improvements](docs/FUTURE_IMPROVEMENTS.md)
- [Known Limitations](docs/KNOWN_LIMITATIONS.md)

## Task Packages
- [Task 1 README](tasks/task1-computer-vision/README.md)
- [Task 2 README](tasks/task2-sentiment-analysis/README.md)
- [Major Project README](tasks/major-project/README.md)

## Testing
```bash
pytest
cd frontend && npm run build
```

## Deployment
```bash
docker compose up --build
```

Additional deployment examples are in `deployment/render.yaml` and `deployment/railway.json`.

## License
MIT License. See [LICENSE](LICENSE).
