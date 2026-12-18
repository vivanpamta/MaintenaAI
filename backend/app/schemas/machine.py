"""Pydantic response schemas for registered machines."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

MachineType = Literal["L", "M", "H"]


class MachineSummary(BaseModel):
    """Public representation of a registered machine."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    machine_code: str
    name: str
    machine_type: MachineType
    is_seed: bool
    created_at: datetime
    prediction_count: int = 0


class MachineListResponse(BaseModel):
    """Response container for machine listings."""

    items: list[MachineSummary]
    total: int


class MachineDetailResponse(MachineSummary):
    """Detailed machine representation including prediction summary counts."""

    failure_count: int = 0
    latest_prediction_at: datetime | None = None
