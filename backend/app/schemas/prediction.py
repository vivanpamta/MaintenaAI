"""Schemas for machine failure prediction requests, responses, and history."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MachineType = Literal["L", "M", "H"]


class PredictionRequest(BaseModel):
    """Validated input features matching the UCI AI4I 2020 raw feature set."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    machine_id: int | None = Field(
        default=None,
        gt=0,
        description="Optional registered machine ID to associate with this prediction.",
    )
    machine_type: MachineType = Field(
        ...,
        alias="Type",
        description="Machine quality variant: L, M, or H.",
    )
    air_temperature: float = Field(
        ...,
        alias="Air temperature",
        gt=0,
        allow_inf_nan=False,
        description="Air temperature in Kelvin (> 0).",
    )
    process_temperature: float = Field(
        ...,
        alias="Process temperature",
        gt=0,
        allow_inf_nan=False,
        description="Process temperature in Kelvin (> 0).",
    )
    rotational_speed: float = Field(
        ...,
        alias="Rotational speed",
        gt=0,
        allow_inf_nan=False,
        description="Rotational speed in rpm (> 0).",
    )
    torque: float = Field(
        ...,
        alias="Torque",
        ge=0,
        allow_inf_nan=False,
        description="Torque in Nm (>= 0).",
    )
    tool_wear: float = Field(
        ...,
        alias="Tool wear",
        ge=0,
        allow_inf_nan=False,
        description="Tool wear in minutes (>= 0).",
    )

    @field_validator(
        "machine_id",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
        mode="before",
    )
    @classmethod
    def reject_booleans_and_non_finite(cls, value: object) -> object:
        """Reject boolean values and non-finite floats before coercion."""
        if isinstance(value, bool):
            raise ValueError("Boolean values are not valid numeric inputs.")
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError("Numeric sensor inputs must be finite.")
        return value


class PredictionResponse(BaseModel):
    """Structured prediction output from the finalized ML pipeline."""

    prediction_id: int | None = None
    machine_id: int | None = None
    predicted_at: datetime | None = None
    failure_probability: float = Field(..., ge=0.0, le=1.0)
    prediction: Literal["Failure", "Healthy"]
    predicted_label: Literal[0, 1]
    threshold_used: float = Field(..., gt=0.0, lt=1.0)
    model_name: str
    engineered_features: dict[str, float]
    interpretation: str


class PredictionHistoryItem(BaseModel):
    """Serialized prediction history record."""

    id: int
    machine_id: int | None = None
    machine_code: str | None = None
    machine_name: str | None = None
    machine_type: MachineType
    air_temperature: float
    process_temperature: float
    rotational_speed: float
    torque: float
    tool_wear: float
    failure_probability: float
    prediction: Literal["Failure", "Healthy"]
    predicted_label: Literal[0, 1]
    classification_threshold: float
    model_name: str
    predicted_at: datetime


class PredictionHistoryListResponse(BaseModel):
    """Paginated prediction history response."""

    items: list[PredictionHistoryItem]
    total: int
    page: int
    page_size: int
    total_pages: int
    has_next: bool
    has_prev: bool
