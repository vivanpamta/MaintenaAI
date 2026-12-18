"""SQLAlchemy ORM models for machines and prediction history."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.database import Base


class Machine(Base):
    """Registered industrial machine asset."""

    __tablename__ = "machines"
    __table_args__ = (
        CheckConstraint("machine_type IN ('L', 'M', 'H')", name="ck_machines_type"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    machine_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    machine_type: Mapped[str] = mapped_column(String(1), nullable=False, index=True)
    is_seed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
    )

    predictions: Mapped[list["PredictionHistory"]] = relationship(
        back_populates="machine",
        passive_deletes=True,
    )


class PredictionHistory(Base):
    """Logged machine failure prediction based on the six original sensor inputs."""

    __tablename__ = "prediction_history"
    __table_args__ = (
        CheckConstraint("machine_type IN ('L', 'M', 'H')", name="ck_prediction_history_type"),
        CheckConstraint("predicted_label IN (0, 1)", name="ck_prediction_history_label"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    machine_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("machines.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # Six original input features (engineered features are derived dynamically, not stored)
    machine_type: Mapped[str] = mapped_column(String(1), nullable=False)
    air_temperature: Mapped[float] = mapped_column(Float, nullable=False)
    process_temperature: Mapped[float] = mapped_column(Float, nullable=False)
    rotational_speed: Mapped[float] = mapped_column(Float, nullable=False)
    torque: Mapped[float] = mapped_column(Float, nullable=False)
    tool_wear: Mapped[float] = mapped_column(Float, nullable=False)

    # Prediction output & model context
    failure_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_label: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    classification_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        index=True,
    )

    machine: Mapped[Machine | None] = relationship(back_populates="predictions")
