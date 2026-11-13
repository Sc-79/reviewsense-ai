from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.crud import (
    create_prediction,
    delete_prediction,
    get_all_predictions,
    get_prediction_statistics,
)
from app.database.connection import Base, engine
from app.database.dependencies import get_db
from app.database.models import Prediction  # noqa: F401 - registers model metadata
from app.ml.predict import predict_sentiment

@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield

app = FastAPI(
    lifespan=lifespan,
    title="ReviewSense AI API",
    description="AI-powered sentiment analysis API with PostgreSQL storage",
    version="1.2.0",
)


class ReviewRequest(BaseModel):
    review: str = Field(
        ...,
        min_length=1,
        description="Customer review text",
    )


class PredictionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    review: str
    sentiment: str
    confidence: float
    created_at: datetime | None = None


@app.get("/")
def home():
    return {
        "message": "Welcome to ReviewSense AI API",
        "status": "running",
    }

@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "reviewsense-api"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    request: ReviewRequest,
    db: Annotated[Session, Depends(get_db)],
):
    try:
        result = predict_sentiment(request.review)

        saved_prediction = create_prediction(
            db=db,
            review=result["review"],
            sentiment=result["sentiment"],
            confidence=result["confidence"],
        )

        return saved_prediction

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except SQLAlchemyError as error:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail="Database operation failed.",
        ) from error


@app.get(
    "/predictions",
    response_model=list[PredictionResponse],
)
def prediction_history(
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    return get_all_predictions(
        db=db,
        skip=offset,
        limit=limit,
    )


@app.get("/statistics")
def prediction_statistics(
    db: Annotated[Session, Depends(get_db)],
):
    return get_prediction_statistics(db)


@app.delete("/predictions/{prediction_id}")
def remove_prediction(
    prediction_id: int,
    db: Annotated[Session, Depends(get_db)],
):
    deleted = delete_prediction(
        db=db,
        prediction_id=prediction_id,
    )

    if deleted is None:
        raise HTTPException(
            status_code=404,
            detail="Prediction not found",
        )

    return {
        "message": "Prediction deleted successfully",
        "deleted_id": prediction_id,
    }
