
import os

import mlflow.sklearn

MODEL_PATH = os.getenv("MODEL_PATH")

if not MODEL_PATH:
    raise RuntimeError(
        "MODEL_PATH environment variable is not configured."
    )

model = mlflow.sklearn.load_model(MODEL_PATH)


def predict_sentiment(review: str) -> dict:
    if not review or not review.strip():
        raise ValueError("Review cannot be empty.")

    prediction = int(model.predict([review])[0])
    probabilities = model.predict_proba([review])[0]

    sentiment = "positive" if prediction == 1 else "negative"
    confidence = float(probabilities[prediction])

    return {
        "review": review,
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
    }
