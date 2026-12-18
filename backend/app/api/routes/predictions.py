"""Prediction history API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.schemas.prediction import (
    PredictionHistoryItem,
    PredictionHistoryListResponse,
)
from backend.app.services.persistence_service import get_prediction_by_id, list_predictions

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.get(
    "",
    response_model=PredictionHistoryListResponse,
    status_code=status.HTTP_200_OK,
    summary="List paginated prediction history",
)
def get_predictions(
    machine_id: int | None = Query(default=None, gt=0),
    predicted_label: int | None = Query(default=None, ge=0, le=1),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> PredictionHistoryListResponse:
    """Return paginated prediction history sorted newest first."""
    return list_predictions(
        db=db,
        machine_id=machine_id,
        predicted_label=predicted_label,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/{prediction_id}",
    response_model=PredictionHistoryItem,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a single prediction record",
)
def get_prediction(
    prediction_id: int = Path(..., gt=0),
    db: Session = Depends(get_db),
) -> PredictionHistoryItem:
    """Return one prediction history record by ID."""
    record = get_prediction_by_id(db, prediction_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with id {prediction_id} not found.",
        )
    return record
