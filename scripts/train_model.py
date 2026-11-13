import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.core.mlflow_config import (
    EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
)

DATA_PATH = PROJECT_ROOT / "data" / "imdb_train_clean.csv"
MODEL_DIR = PROJECT_ROOT / "app" / "ml" / "model"
MODEL_PATH = MODEL_DIR / "sentiment_pipeline.joblib"


def main():
    print("=" * 60)
    print("REVIEWSENSE AI - MLFLOW MODEL TRAINING")
    print("=" * 60)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_csv(DATA_PATH)
    X = df["text"].astype(str)
    y = df["label"].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    max_features = 50000
    ngram_range = (1, 2)
    min_df = 2
    max_df = 0.95
    max_iter = 1000

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_df=max_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=42,
                ),
            ),
        ]
    )

    with mlflow.start_run(run_name="tfidf-logistic-regression"):
        mlflow.log_params(
            {
                "model_type": "LogisticRegression",
                "vectorizer": "TfidfVectorizer",
                "max_features": max_features,
                "ngram_min": ngram_range[0],
                "ngram_max": ngram_range[1],
                "min_df": min_df,
                "max_df": max_df,
                "max_iter": max_iter,
                "test_size": 0.20,
                "random_state": 42,
                "dataset": "IMDb",
                "training_samples": len(X_train),
                "validation_samples": len(X_val),
            }
        )

        print("\nTraining model...")
        model.fit(X_train, y_train)

        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_val, predictions),
            "precision_weighted": precision_score(
                y_val, predictions, average="weighted"
            ),
            "recall_weighted": recall_score(y_val, predictions, average="weighted"),
            "f1_weighted": f1_score(y_val, predictions, average="weighted"),
            "roc_auc": roc_auc_score(y_val, probabilities),
        }

        mlflow.log_metrics(metrics)

        print("\nValidation Metrics:")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nClassification Report:")
        print(
            classification_report(
                y_val,
                predictions,
                target_names=["Negative", "Positive"],
            )
        )

        print("Confusion Matrix:")
        print(confusion_matrix(y_val, predictions))

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="sentiment-model",
        )

        print("\nModel saved:", MODEL_PATH)
        print("MLflow tracking URI:", MLFLOW_TRACKING_URI)
        print("MLflow experiment:", EXPERIMENT_NAME)

    print("\nMLflow training run completed successfully!")


if __name__ == "__main__":
    main()
