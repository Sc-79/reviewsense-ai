import sys
from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.mlflow_config import MLFLOW_TRACKING_URI

# Connect to our MLflow database
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

client = mlflow.MlflowClient()

# Find our logged model
logged_models = client.search_logged_models(experiment_ids=["1"])

target_model = None

for model in logged_models:
    if model.name == "sentiment-model":
        target_model = model
        break

if target_model is None:
    raise RuntimeError("Logged model not found!")

# Register the model
model_uri = f"models:/{target_model.model_id}"

registered_model = mlflow.register_model(
    model_uri=model_uri, name="ReviewSense-Sentiment-Classifier"
)

print("Model registered successfully!")
print("Model name:", registered_model.name)
print("Model version:", registered_model.version)
print("Model URI:", model_uri)
