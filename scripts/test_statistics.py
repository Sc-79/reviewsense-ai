import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.database.connection import SessionLocal
from app.database.crud import get_prediction_statistics


def main():
    db = SessionLocal()

    try:
        statistics = get_prediction_statistics(db)

        print("\nReviewSense AI - Prediction Statistics")
        print("-" * 45)

        for key, value in statistics.items():
            print(f"{key}: {value}")

        print("\nStatistics test completed successfully!")

    except Exception as error:
        db.rollback()
        print("Statistics test failed:", error)
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()
