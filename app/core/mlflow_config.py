from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

MLFLOW_TRACKING_URI = "sqlite:///" + MLFLOW_DB_PATH.as_posix()

EXPERIMENT_NAME = "ReviewSense-AI-Sentiment-Analysis"
