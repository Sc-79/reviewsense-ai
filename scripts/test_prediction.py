import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Import prediction service
from app.ml.predict import predict_sentiment

review = "This product is excellent. I really love it!"

result = predict_sentiment(review)

print("\nPrediction Result:")
print(result)
