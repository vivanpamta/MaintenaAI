"""Read-only analytics and reference metadata API endpoints."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.api.routes.predict import get_prediction_service
from backend.app.db.database import get_db
from backend.app.schemas.analytics import (
    AnalyticsSummaryResponse,
    MachineAnalyticsResponse,
    PredictionTrendsResponse,
    ReferenceResponse,
)
from backend.app.services.analytics_service import (
    MAX_TREND_DAYS,
    AnalyticsRangeError,
    get_analytics_summary,
    get_machine_analytics,
    get_prediction_trends,
    get_reference_metadata,
)
from backend.app.services.prediction_service import PredictionService

router = APIRouter(prefix="/analytics", tags=["analytics"])
reference_router = APIRouter(tags=["reference"])


@router.get(
    "/summary",
    response_model=AnalyticsSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get dashboard analytics summary",
)
def analytics_summary(db: Session = Depends(get_db)) -> AnalyticsSummaryResponse:
    """Return database-derived summary counts and failure rate."""
    return get_analytics_summary(db)


@router.get(
    "/trends",
    response_model=PredictionTrendsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get daily prediction trends",
)
def analytics_trends(
    start_date: date | None = Query(default=None, description="Inclusive start date (YYYY-MM-DD)."),
    end_date: date | None = Query(default=None, description="Inclusive end date (YYYY-MM-DD)."),
    days: int = Query(
        default=14,
        ge=1,
        le=MAX_TREND_DAYS,
        description="Lookback days when start_date is omitted (1-365).",
    ),
    db: Session = Depends(get_db),
) -> PredictionTrendsResponse:
    """Return daily prediction totals chronologically across the requested range."""
    try:
        return get_prediction_trends(db, start_date=start_date, end_date=end_date, days=days)
    except AnalyticsRangeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.get(
    "/machines",
    response_model=MachineAnalyticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get per-machine analytics",
)
def analytics_machines(db: Session = Depends(get_db)) -> MachineAnalyticsResponse:
    """Return prediction counts and failure rates for every registered machine."""
    return get_machine_analytics(db)


@reference_router.get(
    "/reference",
    response_model=ReferenceResponse,
    status_code=status.HTTP_200_OK,
    summary="Get model and sensor reference metadata",
)
def reference_metadata(
    service: PredictionService = Depends(get_prediction_service),
) -> ReferenceResponse:
    """Return supported machine types, sensor specifications, and loaded model settings."""
    return get_reference_metadata(service)
