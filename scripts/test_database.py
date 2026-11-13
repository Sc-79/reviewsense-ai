import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Import database components
from app.database.connection import SessionLocal
from app.database.crud import create_prediction, get_all_predictions, get_prediction


def test_database():

    db = SessionLocal()

    try:
        print("\nConnecting to PostgreSQL...")

        # Step 1: Insert a test prediction
        saved_prediction = create_prediction(
            db=db,
            review="This product is excellent. I really love it!",
            sentiment="positive",
            confidence=0.9673,
        )

        print("\nPrediction saved successfully!")
        print("ID:", saved_prediction.id)
        print("Sentiment:", saved_prediction.sentiment)
        print("Confidence:", saved_prediction.confidence)
        print("Created At:", saved_prediction.created_at)

        # Step 2: Retrieve prediction by ID
        retrieved = get_prediction(db=db, prediction_id=saved_prediction.id)

        print("\nRetrieved prediction from PostgreSQL:")

        if retrieved:
            print("ID:", retrieved.id)
            print("Review:", retrieved.review)
            print("Sentiment:", retrieved.sentiment)
            print("Confidence:", retrieved.confidence)

        # Step 3: Retrieve all predictions
        predictions = get_all_predictions(db)

        print("\nAll database predictions:")
        print("Total predictions:", len(predictions))

        for prediction in predictions:
            print(
                f"ID: {prediction.id} | "
                f"Sentiment: {prediction.sentiment} | "
                f"Confidence: {prediction.confidence}"
            )

        print("\nDATABASE TEST COMPLETED SUCCESSFULLY!")

    except Exception as error:
        db.rollback()
        print("\nDATABASE TEST FAILED!")
        print("Error:", error)
        raise

    finally:
        db.close()
        print("\nDatabase session closed.")


if __name__ == "__main__":
    test_database()
