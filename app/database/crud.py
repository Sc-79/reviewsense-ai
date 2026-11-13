from datetime import date

from sqlalchemy import case, func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.models import Prediction


def get_prediction_statistics(db: Session):
    result = db.query(
        func.count(Prediction.id).label("total"),
        func.sum(case((Prediction.sentiment == "positive", 1), else_=0)).label(
            "positive"
        ),
        func.sum(case((Prediction.sentiment == "negative", 1), else_=0)).label(
            "negative"
        ),
        func.avg(Prediction.confidence).label("average_confidence"),
    ).one()

    total = result.total or 0
    positive = result.positive or 0
    negative = result.negative or 0

    return {
        "total_predictions": total,
        "positive_predictions": positive,
        "negative_predictions": negative,
        "positive_percentage": round((positive / total) * 100, 2) if total > 0 else 0,
        "negative_percentage": round((negative / total) * 100, 2) if total > 0 else 0,
        "average_confidence": round(float(result.average_confidence), 4)
        if result.average_confidence is not None
        else 0,
    }


def create_prediction(
    db: Session,
    review: str,
    sentiment: str,
    confidence: float,
):
    prediction = Prediction(
        review=review,
        sentiment=sentiment,
        confidence=confidence,
    )

    try:
        db.add(prediction)
        db.commit()
        db.refresh(prediction)
        return prediction

    except SQLAlchemyError:
        db.rollback()
        raise


def get_prediction(db: Session, prediction_id: int):
    return db.query(Prediction).filter(Prediction.id == prediction_id).first()


def get_all_predictions(
    db: Session,
    skip: int = 0,
    limit: int = 20,
    start_date: date | None = None,
    end_date: date | None = None,
):
    query = db.query(Prediction)

    if start_date is not None:
        query = query.filter(func.date(Prediction.created_at) >= start_date)

    if end_date is not None:
        query = query.filter(func.date(Prediction.created_at) <= end_date)

    return query.order_by(Prediction.id.desc()).offset(skip).limit(limit).all()


def delete_prediction(db: Session, prediction_id: int):
    prediction = db.query(Prediction).filter(Prediction.id == prediction_id).first()

    if prediction is None:
        return None

    db.delete(prediction)
    db.commit()

    return prediction
