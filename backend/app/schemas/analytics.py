"""Pydantic response schemas for analytics and reference endpoints."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel

MachineType = Literal["L", "M", "H"]


class AnalyticsSummaryResponse(BaseModel):
    """Database-derived dashboard summary metrics."""

    total_machines: int
    total_predictions: int
    predicted_failures: int
    predicted_healthy: int
    failure_rate: float
    latest_prediction_at: datetime | None = None
    machines_by_type: dict[MachineType, int]


class DailyTrendItem(BaseModel):
    """Daily aggregated prediction counts."""

    date: date
    total_predictions: int
    predicted_failures: int
    predicted_healthy: int


class PredictionTrendsResponse(BaseModel):
    """Chronological daily prediction trends across a date range."""

    start_date: date
    end_date: date
    total_days: int
    items: list[DailyTrendItem]


class MachineAnalyticsItem(BaseModel):
    """Per-machine prediction summary statistics."""

    machine_id: int
    machine_code: str
    machine_name: str
    machine_type: MachineType
    total_predictions: int
    predicted_failures: int
    predicted_healthy: int
    failure_rate: float
    latest_prediction_at: datetime | None = None


class MachineAnalyticsResponse(BaseModel):
    """Container for per-machine analytics."""

    items: list[MachineAnalyticsItem]
    total_machines: int


class MachineTypeInfo(BaseModel):
    """Metadata describing a supported machine quality variant."""

    code: MachineType
    label: str
    description: str


class SensorFeatureInfo(BaseModel):
    """Frontend-friendly specification for one model input feature."""

    name: str
    field_key: str
    data_type: Literal["categorical", "numeric"]
    unit: str | None = None
    description: str


class ReferenceResponse(BaseModel):
    """Model metadata and sensor feature reference definitions."""

    model_name: str
    classification_threshold: float
    supported_machine_types: list[MachineTypeInfo]
    sensor_features: list[SensorFeatureInfo]
