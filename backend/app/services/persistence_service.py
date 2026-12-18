"""Database persistence and query services for machines and prediction history."""

from __future__ import annotations

import math

from sqlalchemy import case, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from backend.app.db.models import Machine, PredictionHistory
from backend.app.schemas.machine import (
    MachineDetailResponse,
    MachineListResponse,
    MachineSummary,
)
from backend.app.schemas.prediction import (
    PredictionHistoryItem,
    PredictionHistoryListResponse,
    PredictionRequest,
    PredictionResponse,
)


class PersistenceError(RuntimeError):
    """Raised when a database write operation fails and is rolled back."""


def get_machine_or_none(db: Session, machine_id: int) -> Machine | None:
    """Return a Machine row by primary key or None if not found."""
    return db.get(Machine, machine_id)


def save_prediction_record(
    db: Session,
    payload: PredictionRequest,
    prediction: PredictionResponse,
) -> PredictionHistory:
    """Persist a prediction to PredictionHistory with rollback on failure."""
    record = PredictionHistory(
        machine_id=payload.machine_id,
        machine_type=payload.machine_type,
        air_temperature=float(payload.air_temperature),
        process_temperature=float(payload.process_temperature),
        rotational_speed=float(payload.rotational_speed),
        torque=float(payload.torque),
        tool_wear=float(payload.tool_wear),
        failure_probability=float(prediction.failure_probability),
        predicted_label=int(prediction.predicted_label),
        classification_threshold=float(prediction.threshold_used),
        model_name=prediction.model_name,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except SQLAlchemyError as exc:
        db.rollback()
        raise PersistenceError("Failed to persist prediction history.") from exc


def list_machines(
    db: Session,
    machine_type: str | None = None,
) -> MachineListResponse:
    """Return registered machines with aggregated prediction counts."""
    stmt = (
        select(
            Machine,
            func.count(PredictionHistory.id).label("prediction_count"),
        )
        .outerjoin(PredictionHistory, PredictionHistory.machine_id == Machine.id)
        .group_by(Machine.id)
        .order_by(Machine.id.asc())
    )
    if machine_type is not None:
        stmt = stmt.where(Machine.machine_type == machine_type)

    rows = db.execute(stmt).all()
    items = [
        MachineSummary(
            id=machine.id,
            machine_code=machine.machine_code,
            name=machine.name,
            machine_type=machine.machine_type,
            is_seed=machine.is_seed,
            created_at=machine.created_at,
            prediction_count=int(pred_count),
        )
        for machine, pred_count in rows
    ]
    return MachineListResponse(items=items, total=len(items))


def get_machine_detail(db: Session, machine_id: int) -> MachineDetailResponse | None:
    """Return a single machine with prediction and failure summary statistics."""
    machine = db.get(Machine, machine_id)
    if machine is None:
        return None

    stats_stmt = select(
        func.count(PredictionHistory.id),
        func.coalesce(
            func.sum(case((PredictionHistory.predicted_label == 1, 1), else_=0)),
            0,
        ),
        func.max(PredictionHistory.predicted_at),
    ).where(PredictionHistory.machine_id == machine_id)

    pred_count, failure_count, latest_at = db.execute(stats_stmt).one()
    return MachineDetailResponse(
        id=machine.id,
        machine_code=machine.machine_code,
        name=machine.name,
        machine_type=machine.machine_type,
        is_seed=machine.is_seed,
        created_at=machine.created_at,
        prediction_count=int(pred_count or 0),
        failure_count=int(failure_count or 0),
        latest_prediction_at=latest_at,
    )


def _to_history_item(record: PredictionHistory) -> PredictionHistoryItem:
    """Convert an ORM PredictionHistory row into its public response schema."""
    return PredictionHistoryItem(
        id=record.id,
        machine_id=record.machine_id,
        machine_code=record.machine.machine_code if record.machine else None,
        machine_name=record.machine.name if record.machine else None,
        machine_type=record.machine_type,
        air_temperature=record.air_temperature,
        process_temperature=record.process_temperature,
        rotational_speed=record.rotational_speed,
        torque=record.torque,
        tool_wear=record.tool_wear,
        failure_probability=record.failure_probability,
        prediction="Failure" if record.predicted_label == 1 else "Healthy",
        predicted_label=record.predicted_label,
        classification_threshold=record.classification_threshold,
        model_name=record.model_name,
        predicted_at=record.predicted_at,
    )


def list_predictions(
    db: Session,
    machine_id: int | None = None,
    predicted_label: int | None = None,
    page: int = 1,
    page_size: int = 20,
) -> PredictionHistoryListResponse:
    """Return paginated prediction history sorted newest-first."""
    filters = []
    if machine_id is not None:
        filters.append(PredictionHistory.machine_id == machine_id)
    if predicted_label is not None:
        filters.append(PredictionHistory.predicted_label == predicted_label)

    total = int(
        db.scalar(select(func.count()).select_from(PredictionHistory).where(*filters)) or 0
    )

    stmt = (
        select(PredictionHistory)
        .options(selectinload(PredictionHistory.machine))
        .where(*filters)
        .order_by(PredictionHistory.predicted_at.desc(), PredictionHistory.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    rows = db.scalars(stmt).all()
    items = [_to_history_item(row) for row in rows]

    total_pages = math.ceil(total / page_size) if total > 0 else 0
    return PredictionHistoryListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        has_next=page < total_pages,
        has_prev=page > 1 and total > 0,
    )


def get_prediction_by_id(db: Session, prediction_id: int) -> PredictionHistoryItem | None:
    """Return one PredictionHistory record by ID or None if missing."""
    stmt = (
        select(PredictionHistory)
        .options(selectinload(PredictionHistory.machine))
        .where(PredictionHistory.id == prediction_id)
    )
    record = db.scalar(stmt)
    return _to_history_item(record) if record is not None else None
