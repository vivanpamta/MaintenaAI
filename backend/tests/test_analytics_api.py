"""Focused tests for Phase 4D analytics and reference endpoints."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.db.database import build_engine, build_session_factory, get_db
from backend.app.db.init_db import init_db
from backend.app.db.models import PredictionHistory
from backend.app.main import app


@pytest.fixture()
def empty_db(tmp_path: Path):
    """Provide an isolated empty (unseeded) temporary SQLite database."""
    db_file = tmp_path / "analytics_empty.db"
    db_engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(bind_engine=db_engine, seed=False)
    session_factory = build_session_factory(db_engine)

    def _override_get_db():
        with session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield session_factory
    finally:
        app.dependency_overrides.pop(get_db, None)
        db_engine.dispose()


@pytest.fixture()
def seeded_db(tmp_path: Path):
    """Provide an isolated seeded temporary SQLite database."""
    db_file = tmp_path / "analytics_seeded.db"
    db_engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(bind_engine=db_engine, seed=True)
    session_factory = build_session_factory(db_engine)

    def _override_get_db():
        with session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield session_factory
    finally:
        app.dependency_overrides.pop(get_db, None)
        db_engine.dispose()


def _make_prediction(
    *,
    machine_id: int | None,
    label: int,
    predicted_at: datetime,
) -> PredictionHistory:
    return PredictionHistory(
        machine_id=machine_id,
        machine_type="L",
        air_temperature=298.1,
        process_temperature=308.6,
        rotational_speed=1408.0 if label == 1 else 1551.0,
        torque=55.0 if label == 1 else 42.8,
        tool_wear=210.0 if label == 1 else 0.0,
        failure_probability=0.55 if label == 1 else 0.0,
        predicted_label=label,
        classification_threshold=0.29,
        model_name="Random Forest",
        predicted_at=predicted_at,
    )


def test_empty_database_summary_and_machines(empty_db):
    with TestClient(app) as client:
        summary = client.get("/api/analytics/summary")
        machines = client.get("/api/analytics/machines")

    assert summary.status_code == 200
    assert summary.json() == {
        "total_machines": 0,
        "total_predictions": 0,
        "predicted_failures": 0,
        "predicted_healthy": 0,
        "failure_rate": 0.0,
        "latest_prediction_at": None,
        "machines_by_type": {"L": 0, "M": 0, "H": 0},
    }

    assert machines.status_code == 200
    assert machines.json() == {"items": [], "total_machines": 0}


def test_summary_counts_failure_rate_and_type_distribution(seeded_db):
    t1 = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 18, 14, 30, tzinfo=timezone.utc)
    with seeded_db() as db:
        db.add_all(
            [
                _make_prediction(machine_id=1, label=1, predicted_at=t1),
                _make_prediction(machine_id=1, label=0, predicted_at=t1 + timedelta(hours=1)),
                _make_prediction(machine_id=2, label=0, predicted_at=t2),
                _make_prediction(machine_id=None, label=1, predicted_at=t2),
            ]
        )
        db.commit()

    with TestClient(app) as client:
        res = client.get("/api/analytics/summary")

    assert res.status_code == 200
    body = res.json()
    assert body["total_machines"] == 6
    assert body["machines_by_type"] == {"L": 2, "M": 2, "H": 2}
    assert body["total_predictions"] == 4
    assert body["predicted_failures"] == 2
    assert body["predicted_healthy"] == 2
    assert body["failure_rate"] == 0.5
    assert body["latest_prediction_at"].startswith("2026-12-18T14:30:00")


def test_trends_chronological_missing_days_and_validation(seeded_db):
    day1 = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)
    day3 = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
    with seeded_db() as db:
        db.add_all(
            [
                _make_prediction(machine_id=1, label=1, predicted_at=day1),
                _make_prediction(machine_id=1, label=0, predicted_at=day1 + timedelta(hours=2)),
                _make_prediction(machine_id=2, label=1, predicted_at=day3),
            ]
        )
        db.commit()

    with TestClient(app) as client:
        res = client.get(
            "/api/analytics/trends",
            params={"start_date": "2026-12-10", "end_date": "2026-12-13"},
        )
        bad_order = client.get(
            "/api/analytics/trends",
            params={"start_date": "2026-12-15", "end_date": "2026-12-10"},
        )
        too_wide = client.get(
            "/api/analytics/trends",
            params={"start_date": "2025-01-01", "end_date": "2026-12-18"},
        )
        bad_days = client.get("/api/analytics/trends", params={"days": 0})

    assert res.status_code == 200
    body = res.json()
    assert body["start_date"] == "2026-12-10"
    assert body["end_date"] == "2026-12-13"
    assert body["total_days"] == 4
    assert body["items"] == [
        {"date": "2026-12-10", "total_predictions": 2, "predicted_failures": 1, "predicted_healthy": 1},
        {"date": "2026-12-11", "total_predictions": 0, "predicted_failures": 0, "predicted_healthy": 0},
        {"date": "2026-12-12", "total_predictions": 1, "predicted_failures": 1, "predicted_healthy": 0},
        {"date": "2026-12-13", "total_predictions": 0, "predicted_failures": 0, "predicted_healthy": 0},
    ]

    assert bad_order.status_code == 422
    assert too_wide.status_code == 422
    assert bad_days.status_code == 422


def test_machine_analytics_includes_zero_prediction_machines(seeded_db):
    t1 = datetime(2026, 12, 17, 11, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    with seeded_db() as db:
        db.add_all(
            [
                _make_prediction(machine_id=1, label=1, predicted_at=t1),
                _make_prediction(machine_id=1, label=1, predicted_at=t2),
                _make_prediction(machine_id=1, label=0, predicted_at=t1),
                _make_prediction(machine_id=3, label=0, predicted_at=t1),
            ]
        )
        db.commit()

    with TestClient(app) as client:
        res = client.get("/api/analytics/machines")

    assert res.status_code == 200
    body = res.json()
    assert body["total_machines"] == 6
    by_id = {item["machine_id"]: item for item in body["items"]}

    assert by_id[1]["machine_code"] == "MCH-L-001"
    assert by_id[1]["total_predictions"] == 3
    assert by_id[1]["predicted_failures"] == 2
    assert by_id[1]["predicted_healthy"] == 1
    assert by_id[1]["failure_rate"] == 0.6667
    assert by_id[1]["latest_prediction_at"].startswith("2026-12-18T12:00:00")

    assert by_id[3]["total_predictions"] == 1
    assert by_id[3]["predicted_failures"] == 0
    assert by_id[3]["predicted_healthy"] == 1
    assert by_id[3]["failure_rate"] == 0.0

    # Machines with zero predictions still appear safely
    assert by_id[6]["total_predictions"] == 0
    assert by_id[6]["failure_rate"] == 0.0
    assert by_id[6]["latest_prediction_at"] is None


def test_reference_endpoint_matches_model_metadata_and_sensors(seeded_db):
    metadata = json.loads((settings.artifacts_dir / "model_metadata.json").read_text(encoding="utf-8"))
    with TestClient(app) as client:
        res = client.get("/api/reference")
        health = client.get("/api/health")

    assert health.status_code == 200
    assert res.status_code == 200
    body = res.json()
    assert body["model_name"] == metadata["model_name"]
    assert body["classification_threshold"] == metadata["classification_threshold"]
    assert [m["code"] for m in body["supported_machine_types"]] == ["L", "M", "H"]
    assert [f["name"] for f in body["sensor_features"]] == metadata["features"]["raw_input_features"]
    units_by_name = {f["name"]: f["unit"] for f in body["sensor_features"]}
    assert units_by_name == {
        "Type": None,
        "Air temperature": "K",
        "Process temperature": "K",
        "Rotational speed": "rpm",
        "Torque": "Nm",
        "Tool wear": "min",
    }
