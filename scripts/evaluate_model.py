from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "imdb_test_clean.csv"
MODEL_PATH = PROJECT_ROOT / "app" / "ml" / "model" / "sentiment_pipeline.joblib"


def main():
    print("=" * 60)
    print("REVIEWSENSE AI - INDEPENDENT TEST EVALUATION")
    print("=" * 60)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Test dataset not found: {DATA_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    # Load independent test data
    df = pd.read_csv(DATA_PATH)

    X_test = df["text"].astype(str)
    y_test = df["label"].astype(int)

    # Load the trained pipeline
    model = joblib.load(MODEL_PATH)

    print("\nTest dataset shape:", df.shape)

    # Generate predictions
    print("\nGenerating predictions...")
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    probabilities = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probabilities)

    print("\nTest Accuracy:", round(accuracy, 4))
    print("ROC-AUC Score:", round(auc, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Negative", "Positive"],
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nIndependent test evaluation completed!")


if __name__ == "__main__":
    main()
