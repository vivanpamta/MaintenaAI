"""Read-only SQLAlchemy analytics and reference metadata services."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from backend.app.db.models import Machine, PredictionHistory
from backend.app.schemas.analytics import (
    AnalyticsSummaryResponse,
    DailyTrendItem,
    MachineAnalyticsItem,
    MachineAnalyticsResponse,
    MachineType,
    MachineTypeInfo,
    PredictionTrendsResponse,
    ReferenceResponse,
    SensorFeatureInfo,
)
from backend.app.services.prediction_service import PredictionService

MAX_TREND_DAYS = 365

SUPPORTED_MACHINE_TYPES: tuple[MachineTypeInfo, ...] = (
    MachineTypeInfo(code="L", label="Low", description="Low-quality product variant (60% of UCI AI4I fleet)."),
    MachineTypeInfo(code="M", label="Medium", description="Medium-quality product variant (30% of UCI AI4I fleet)."),
    MachineTypeInfo(code="H", label="High", description="High-quality product variant (10% of UCI AI4I fleet)."),
)

SENSOR_FEATURE_SPECS: dict[str, SensorFeatureInfo] = {
    "Type": SensorFeatureInfo(
        name="Type",
        field_key="machine_type",
        data_type="categorical",
        unit=None,
        description="Machine quality variant category: L (Low), M (Medium), or H (High).",
    ),
    "Air temperature": SensorFeatureInfo(
        name="Air temperature",
        field_key="air_temperature",
        data_type="numeric",
        unit="K",
        description="Ambient air temperature around the milling process in Kelvin.",
    ),
    "Process temperature": SensorFeatureInfo(
        name="Process temperature",
        field_key="process_temperature",
        data_type="numeric",
        unit="K",
        description="Operating process temperature measured inside the machine in Kelvin.",
    ),
    "Rotational speed": SensorFeatureInfo(
        name="Rotational speed",
        field_key="rotational_speed",
        data_type="numeric",
        unit="rpm",
        description="Spindle rotational speed in revolutions per minute.",
    ),
    "Torque": SensorFeatureInfo(
        name="Torque",
        field_key="torque",
        data_type="numeric",
        unit="Nm",
        description="Mechanical rotational torque applied during operation in Newton-meters.",
    ),
    "Tool wear": SensorFeatureInfo(
        name="Tool wear",
        field_key="tool_wear",
        data_type="numeric",
        unit="min",
        description="Cumulative tool wear duration accumulated in minutes.",
    ),
}


class AnalyticsRangeError(ValueError):
    """Raised when requested analytics date parameters are invalid."""


def get_analytics_summary(db: Session) -> AnalyticsSummaryResponse:
    """Compute dashboard summary metrics directly via SQLAlchemy aggregates."""
    type_counts_rows = db.execute(
        select(Machine.machine_type, func.count(Machine.id)).group_by(Machine.machine_type)
    ).all()
    machines_by_type: dict[MachineType, int] = {"L": 0, "M": 0, "H": 0}
    for m_type, cnt in type_counts_rows:
        if m_type in machines_by_type:
            machines_by_type[m_type] = int(cnt)

    total_machines = sum(machines_by_type.values())

    pred_stmt = select(
        func.count(PredictionHistory.id),
        func.coalesce(
            func.sum(case((PredictionHistory.predicted_label == 1, 1), else_=0)),
            0,
        ),
        func.coalesce(
            func.sum(case((PredictionHistory.predicted_label == 0, 1), else_=0)),
            0,
        ),
        func.max(PredictionHistory.predicted_at),
    ).select_from(PredictionHistory)

    total_preds, failures, healthy, latest_at = db.execute(pred_stmt).one()
    total_predictions = int(total_preds or 0)
    predicted_failures = int(failures or 0)
    predicted_healthy = int(healthy or 0)
    failure_rate = round(predicted_failures / total_predictions, 4) if total_predictions > 0 else 0.0

    return AnalyticsSummaryResponse(
        total_machines=total_machines,
        total_predictions=total_predictions,
        predicted_failures=predicted_failures,
        predicted_healthy=predicted_healthy,
        failure_rate=failure_rate,
        latest_prediction_at=latest_at,
        machines_by_type=machines_by_type,
    )


def get_prediction_trends(
    db: Session,
    start_date: date | None = None,
    end_date: date | None = None,
    days: int = 14,
) -> PredictionTrendsResponse:
    """Aggregate daily prediction totals chronologically across a validated date range."""
    resolved_end = end_date if end_date is not None else datetime.now(timezone.utc).date()
    resolved_start = start_date if start_date is not None else (resolved_end - timedelta(days=days - 1))

    if resolved_start > resolved_end:
        raise AnalyticsRangeError("start_date must be on or before end_date.")

    total_days = (resolved_end - resolved_start).days + 1
    if total_days > MAX_TREND_DAYS:
        raise AnalyticsRangeError(f"Date range cannot exceed {MAX_TREND_DAYS} days.")

    start_dt = datetime.combine(resolved_start, time.min, tzinfo=timezone.utc)
    end_dt_exclusive = datetime.combine(resolved_end + timedelta(days=1), time.min, tzinfo=timezone.utc)

    day_expr = func.date(PredictionHistory.predicted_at)
    stmt = (
        select(
            day_expr.label("day"),
            func.count(PredictionHistory.id).label("total"),
            func.coalesce(
                func.sum(case((PredictionHistory.predicted_label == 1, 1), else_=0)),
                0,
            ).label("failures"),
            func.coalesce(
                func.sum(case((PredictionHistory.predicted_label == 0, 1), else_=0)),
                0,
            ).label("healthy"),
        )
        .where(
            PredictionHistory.predicted_at >= start_dt,
            PredictionHistory.predicted_at < end_dt_exclusive,
        )
        .group_by(day_expr)
        .order_by(day_expr.asc())
    )

    counts_by_day: dict[date, tuple[int, int, int]] = {}
    for row_day, total_cnt, fail_cnt, healthy_cnt in db.execute(stmt).all():
        parsed_day = row_day if isinstance(row_day, date) else date.fromisoformat(str(row_day))
        counts_by_day[parsed_day] = (int(total_cnt), int(fail_cnt), int(healthy_cnt))

    items: list[DailyTrendItem] = []
    for offset in range(total_days):
        current_day = resolved_start + timedelta(days=offset)
        total_cnt, fail_cnt, healthy_cnt = counts_by_day.get(current_day, (0, 0, 0))
        items.append(
            DailyTrendItem(
                date=current_day,
                total_predictions=total_cnt,
                predicted_failures=fail_cnt,
                predicted_healthy=healthy_cnt,
            )
        )

    return PredictionTrendsResponse(
        start_date=resolved_start,
        end_date=resolved_end,
        total_days=total_days,
        items=items,
    )


def get_machine_analytics(db: Session) -> MachineAnalyticsResponse:
    """Compute per-machine prediction statistics using one outer-join aggregate query."""
    stmt = (
        select(
            Machine.id,
            Machine.machine_code,
            Machine.name,
            Machine.machine_type,
            func.count(PredictionHistory.id).label("total_predictions"),
            func.coalesce(
                func.sum(case((PredictionHistory.predicted_label == 1, 1), else_=0)),
                0,
            ).label("predicted_failures"),
            func.coalesce(
                func.sum(case((PredictionHistory.predicted_label == 0, 1), else_=0)),
                0,
            ).label("predicted_healthy"),
            func.max(PredictionHistory.predicted_at).label("latest_prediction_at"),
        )
        .outerjoin(PredictionHistory, PredictionHistory.machine_id == Machine.id)
        .group_by(Machine.id, Machine.machine_code, Machine.name, Machine.machine_type)
        .order_by(Machine.id.asc())
    )

    items: list[MachineAnalyticsItem] = []
    for m_id, m_code, m_name, m_type, total_preds, failures, healthy, latest_at in db.execute(stmt).all():
        total_count = int(total_preds or 0)
        fail_count = int(failures or 0)
        healthy_count = int(healthy or 0)
        failure_rate = round(fail_count / total_count, 4) if total_count > 0 else 0.0
        items.append(
            MachineAnalyticsItem(
                machine_id=m_id,
                machine_code=m_code,
                machine_name=m_name,
                machine_type=m_type,
                total_predictions=total_count,
                predicted_failures=fail_count,
                predicted_healthy=healthy_count,
                failure_rate=failure_rate,
                latest_prediction_at=latest_at,
            )
        )

    return MachineAnalyticsResponse(items=items, total_machines=len(items))


def get_reference_metadata(service: PredictionService) -> ReferenceResponse:
    """Return frontend reference definitions paired with startup-loaded model metadata."""
    ordered_features = [SENSOR_FEATURE_SPECS[name] for name in service.raw_input_features]
    return ReferenceResponse(
        model_name=service.model_name,
        classification_threshold=service.threshold,
        supported_machine_types=list(SUPPORTED_MACHINE_TYPES),
        sensor_features=ordered_features,
    )
