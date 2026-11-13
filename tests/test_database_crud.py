import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.database.crud import (
    create_prediction,
    delete_prediction,
    get_all_predictions,
    get_prediction,
)


def test_create_prediction_rolls_back_on_database_error():
    mock_db = MagicMock()

    mock_db.commit.side_effect = SQLAlchemyError("Simulated database failure")

    with pytest.raises(SQLAlchemyError):
        create_prediction(
            db=mock_db, review="Test review", sentiment="positive", confidence=0.95
        )

    mock_db.add.assert_called_once()
    mock_db.commit.assert_called_once()
    mock_db.rollback.assert_called_once()


def test_create_prediction():
    mock_db = MagicMock()

    prediction = create_prediction(
        db=mock_db, review="Excellent product", sentiment="positive", confidence=0.95
    )

    mock_db.add.assert_called_once()
    mock_db.commit.assert_called_once()
    mock_db.refresh.assert_called_once_with(prediction)

    assert prediction.review == "Excellent product"
    assert prediction.sentiment == "positive"
    assert prediction.confidence == 0.95


def test_get_prediction():
    mock_db = MagicMock()
    mock_query = mock_db.query.return_value
    mock_filter = mock_query.filter.return_value

    expected_prediction = MagicMock()
    mock_filter.first.return_value = expected_prediction

    result = get_prediction(mock_db, prediction_id=1)

    assert result is expected_prediction


def test_get_all_predictions():
    mock_db = MagicMock()
    mock_query = mock_db.query.return_value
    mock_order = mock_query.order_by.return_value
    mock_offset = mock_order.offset.return_value
    mock_limit = mock_offset.limit.return_value

    expected_predictions = [MagicMock(), MagicMock()]
    mock_limit.all.return_value = expected_predictions

    result = get_all_predictions(mock_db, skip=0, limit=20)

    assert result == expected_predictions


def test_delete_prediction():
    mock_db = MagicMock()
    mock_query = mock_db.query.return_value
    mock_filter = mock_query.filter.return_value

    expected_prediction = MagicMock()
    mock_filter.first.return_value = expected_prediction

    result = delete_prediction(mock_db, prediction_id=1)

    assert result is expected_prediction
    mock_db.delete.assert_called_once_with(expected_prediction)
    mock_db.commit.assert_called_once()


def test_delete_nonexistent_prediction():
    mock_db = MagicMock()
    mock_query = mock_db.query.return_value
    mock_filter = mock_query.filter.return_value

    mock_filter.first.return_value = None

    result = delete_prediction(mock_db, prediction_id=999999)

    assert result is None
    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()
