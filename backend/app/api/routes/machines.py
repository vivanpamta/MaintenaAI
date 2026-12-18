"""Machine inventory API endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from sqlalchemy.orm import Session

from backend.app.db.database import get_db
from backend.app.schemas.machine import MachineDetailResponse, MachineListResponse
from backend.app.services.persistence_service import get_machine_detail, list_machines

router = APIRouter(prefix="/machines", tags=["machines"])


@router.get(
    "",
    response_model=MachineListResponse,
    status_code=status.HTTP_200_OK,
    summary="List registered machines",
)
def get_machines(
    machine_type: Literal["L", "M", "H"] | None = Query(
        default=None,
        description="Optional machine type filter (L, M, or H).",
    ),
    db: Session = Depends(get_db),
) -> MachineListResponse:
    """Return registered machines ordered by ID."""
    return list_machines(db, machine_type=machine_type)


@router.get(
    "/{machine_id}",
    response_model=MachineDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve machine details",
)
def get_machine(
    machine_id: int = Path(..., gt=0),
    db: Session = Depends(get_db),
) -> MachineDetailResponse:
    """Return one machine and its prediction summary statistics."""
    machine = get_machine_detail(db, machine_id)
    if machine is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Machine with id {machine_id} not found.",
        )
    return machine
