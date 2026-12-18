"""Focused tests for Phase 4B database configuration, models, init, and seeding."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import IntegrityError

from backend.app.core.config import REPO_ROOT, Settings
from backend.app.db.database import build_engine, build_session_factory
from backend.app.db.init_db import init_db
from backend.app.db.models import Machine, PredictionHistory
from backend.app.db.seed import DEFAULT_SEED_MACHINES, seed_machines


@pytest.fixture()
def temp_db(tmp_path: Path):
    """Provide an isolated temporary SQLite file engine and session factory."""
    db_file = tmp_path / "test_maintena.db"
    db_engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    session_factory = build_session_factory(db_engine)
    try:
        yield db_engine, session_factory
    finally:
        db_engine.dispose()


def test_sqlite_connection_and_foreign_key_pragma():
    mem_engine = build_engine("sqlite:///:memory:")
    try:
        with mem_engine.connect() as conn:
            assert conn.execute(text("SELECT 1")).scalar_one() == 1
            assert conn.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
    finally:
        mem_engine.dispose()


def test_postgresql_url_normalization_is_portable():
    s1 = Settings(database_url="postgres://user:pass@host:5432/maintena")
    s2 = Settings(database_url="postgresql://user:pass@host:5432/maintena")
    assert s1.database_url == "postgresql+psycopg://user:pass@host:5432/maintena"
    assert s2.database_url == "postgresql+psycopg://user:pass@host:5432/maintena"


def test_table_creation_and_repeated_initialization_preserves_data(temp_db):
    db_engine, session_factory = temp_db

    first = init_db(bind_engine=db_engine, seed=False)
    assert set(first["tables"]) == {"machines", "prediction_history"}

    inspector = inspect(db_engine)
    machine_cols = {c["name"] for c in inspector.get_columns("machines")}
    pred_cols = {c["name"] for c in inspector.get_columns("prediction_history")}

    assert {"id", "machine_code", "name", "machine_type", "is_seed", "created_at"}.issubset(machine_cols)
    assert {
        "id",
        "machine_id",
        "machine_type",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
        "failure_probability",
        "predicted_label",
        "classification_threshold",
        "model_name",
        "predicted_at",
    }.issubset(pred_cols)

    # Insert user machine, then run init_db again -> must preserve user machine
    with session_factory() as db:
        db.add(Machine(machine_code="USR-M-01", name="Custom Mill", machine_type="M", is_seed=False))
        db.commit()

    second = init_db(bind_engine=db_engine, seed=False)
    assert set(second["tables"]) == {"machines", "prediction_history"}

    with session_factory() as db:
        custom = db.scalar(select(Machine).where(Machine.machine_code == "USR-M-01"))
        assert custom is not None
        assert custom.name == "Custom Mill"


def test_machine_creation_retrieval_and_constraints(temp_db):
    db_engine, session_factory = temp_db
    init_db(bind_engine=db_engine, seed=False)

    with session_factory() as db:
        machine = Machine(machine_code="TEST-H-01", name="Test Unit", machine_type="H", is_seed=False)
        db.add(machine)
        db.commit()
        db.refresh(machine)
        assert machine.id is not None
        assert machine.created_at is not None

        fetched = db.get(Machine, machine.id)
        assert fetched is not None
        assert fetched.machine_code == "TEST-H-01"

        # Duplicate machine_code rejected
        db.add(Machine(machine_code="TEST-H-01", name="Duplicate", machine_type="H"))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Invalid machine_type rejected by check constraint
        db.add(Machine(machine_code="TEST-X-01", name="Bad Type", machine_type="X"))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()


def test_prediction_history_creation_and_foreign_key_behavior(temp_db):
    db_engine, session_factory = temp_db
    init_db(bind_engine=db_engine, seed=False)

    with session_factory() as db:
        machine = Machine(machine_code="MCH-FK-01", name="FK Test Mill", machine_type="L")
        db.add(machine)
        db.commit()
        db.refresh(machine)

        linked = PredictionHistory(
            machine_id=machine.id,
            machine_type="L",
            air_temperature=298.1,
            process_temperature=308.6,
            rotational_speed=1408.0,
            torque=55.0,
            tool_wear=210.0,
            failure_probability=0.55,
            predicted_label=1,
            classification_threshold=0.29,
            model_name="Random Forest",
        )
        standalone = PredictionHistory(
            machine_id=None,
            machine_type="M",
            air_temperature=298.1,
            process_temperature=308.6,
            rotational_speed=1551.0,
            torque=42.8,
            tool_wear=0.0,
            failure_probability=0.0,
            predicted_label=0,
            classification_threshold=0.29,
            model_name="Random Forest",
        )
        db.add_all([linked, standalone])
        db.commit()
        db.refresh(machine)

        assert len(machine.predictions) == 1
        assert machine.predictions[0].failure_probability == 0.55
        assert linked.machine.machine_code == "MCH-FK-01"
        assert standalone.machine is None

        # Non-existent machine_id must fail foreign key enforcement
        bad_fk = PredictionHistory(
            machine_id=99999,
            machine_type="L",
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500.0,
            torque=40.0,
            tool_wear=50.0,
            failure_probability=0.1,
            predicted_label=0,
            classification_threshold=0.29,
            model_name="Random Forest",
        )
        db.add(bad_fk)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Deleting machine preserves PredictionHistory with machine_id set to NULL
        linked_id = linked.id
        db.delete(machine)
        db.commit()
        db.expire_all()

        retained = db.get(PredictionHistory, linked_id)
        assert retained is not None
        assert retained.machine_id is None


def test_idempotent_seeding_and_no_fabricated_predictions(temp_db):
    db_engine, session_factory = temp_db
    init_db(bind_engine=db_engine, seed=False)

    with session_factory() as db:
        first_seed = seed_machines(db)
        second_seed = seed_machines(db)

        assert first_seed["inserted"] == len(DEFAULT_SEED_MACHINES)
        assert first_seed["skipped"] == 0
        assert second_seed["inserted"] == 0
        assert second_seed["skipped"] == len(DEFAULT_SEED_MACHINES)
        assert second_seed["total_machines"] == len(DEFAULT_SEED_MACHINES)

        types = set(db.scalars(select(Machine.machine_type)).all())
        assert types == {"L", "M", "H"}
        assert all(db.scalars(select(Machine.is_seed)).all())

        # Development seeding must never fabricate prediction history
        pred_count = int(db.scalar(select(func.count()).select_from(PredictionHistory)) or 0)
        assert pred_count == 0


def test_sqlite_test_isolation(temp_db):
    dev_db_path = REPO_ROOT / "backend" / "maintena.db"
    existed_before = dev_db_path.exists()
    mtime_before = dev_db_path.stat().st_mtime if existed_before else None

    db_engine, _ = temp_db
    assert str(db_engine.url) != f"sqlite:///{dev_db_path.as_posix()}"
    init_db(bind_engine=db_engine, seed=True)

    assert dev_db_path.exists() == existed_before
    if existed_before:
        assert dev_db_path.stat().st_mtime == mtime_before
