"""Prediction API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.schemas.prediction import PredictionRequest, PredictionResponse
from backend.app.services.persistence_service import (
    PersistenceError,
    get_machine_or_none,
    save_prediction_record,
)
from backend.app.services.prediction_service import PredictionService

router = APIRouter(tags=["prediction"])


def get_prediction_service(request: Request) -> PredictionService:
    """Retrieve the startup-loaded PredictionService from application state."""
    service = getattr(request.app.state, "prediction_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service is not initialized.",
        )
    return service


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict machine failure probability and persist result",
)
def predict_machine_failure(
    payload: PredictionRequest,
    service: PredictionService = Depends(get_prediction_service),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Validate sensor inputs, run ML inference, and persist prediction history."""
    if payload.machine_id is not None:
        machine = get_machine_or_none(db, payload.machine_id)
        if machine is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Machine with id {payload.machine_id} not found.",
            )

    prediction = service.predict(payload)

    try:
        saved = save_prediction_record(db, payload, prediction)
    except PersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return prediction.model_copy(
        update={
            "prediction_id": saved.id,
            "machine_id": saved.machine_id,
            "predicted_at": saved.predicted_at,
        }
    )
