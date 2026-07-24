from pathlib import Path


REQUIRED_ARTIFACTS = [
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "ROADMAP.md",
    ".env.example",
    "docker-compose.yml",
    ".github/workflows/ci.yml",
    "docs/TRANSPARENCY_NOTICE.md",
    "docs/INSTALLATION.md",
    "docs/USER_GUIDE.md",
    "docs/DEVELOPER_GUIDE.md",
    "docs/ARCHITECTURE_GUIDE.md",
    "docs/TESTING_GUIDE.md",
    "docs/DEPLOYMENT_GUIDE.md",
    "docs/TROUBLESHOOTING.md",
    "docs/FAQ.md",
    "docs/FUTURE_IMPROVEMENTS.md",
    "docs/KNOWN_LIMITATIONS.md",
    "docs/ARTIFACT_INDEX.md",
    "tasks/task1-computer-vision/README.md",
    "tasks/task1-computer-vision/SETUP.md",
    "tasks/task2-sentiment-analysis/README.md",
    "tasks/task2-sentiment-analysis/SETUP.md",
    "tasks/major-project/README.md",
    "tasks/major-project/API_DOCUMENTATION.md",
    "outputs/examples/example_predictions.csv",
    "outputs/examples/example_api_response.json",
    "outputs/examples/demo_results_workbook.xlsx",
    "outputs/examples/demo_repository_summary.pdf",
    "logs/sample_backend.log",
]


def test_required_repository_artifacts_exist():
    missing = [artifact for artifact in REQUIRED_ARTIFACTS if not Path(artifact).exists()]
    assert missing == []


def test_transparency_notice_contains_required_labels():
    text = Path("docs/TRANSPARENCY_NOTICE.md").read_text(encoding="utf-8")
    for label in ["Demo", "Prototype", "Sample", "Mock", "Simulated"]:
        assert label in text
