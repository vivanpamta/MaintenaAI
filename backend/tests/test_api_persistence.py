"""Focused tests for Phase 4C prediction persistence, machine, and history APIs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from backend.app.db.database import build_engine, build_session_factory, get_db
from backend.app.db.init_db import init_db
from backend.app.db.models import Machine, PredictionHistory
from backend.app.main import app

HEALTHY_INPUT = {
    "Type": "M",
    "Air temperature": 298.1,
    "Process temperature": 308.6,
    "Rotational speed": 1551,
    "Torque": 42.8,
    "Tool wear": 0,
}

FAILURE_INPUT = {
    "Type": "L",
    "Air temperature": 298.1,
    "Process temperature": 308.6,
    "Rotational speed": 1408,
    "Torque": 55.0,
    "Tool wear": 210,
}


@pytest.fixture()
def db_session_factory(tmp_path: Path):
    """Provide an isolated seeded temporary SQLite DB wired into FastAPI get_db."""
    db_file = tmp_path / "phase4c_test.db"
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


def test_empty_history_and_seeded_machines(db_session_factory):
    with TestClient(app) as client:
        hist_res = client.get("/api/predictions")
        mach_res = client.get("/api/machines")

    assert hist_res.status_code == 200
    assert hist_res.json() == {
        "items": [],
        "total": 0,
        "page": 1,
        "page_size": 20,
        "total_pages": 0,
        "has_next": False,
        "has_prev": False,
    }

    assert mach_res.status_code == 200
    mach_data = mach_res.json()
    assert mach_data["total"] == 6
    assert len(mach_data["items"]) == 6
    assert all(item["prediction_count"] == 0 for item in mach_data["items"])


def test_machine_listing_filter_and_detail_404(db_session_factory):
    with TestClient(app) as client:
        filtered = client.get("/api/machines", params={"machine_type": "H"})
        detail_ok = client.get("/api/machines/1")
        detail_missing = client.get("/api/machines/9999")
        detail_invalid = client.get("/api/machines/0")

    assert filtered.status_code == 200
    assert filtered.json()["total"] == 2
    assert all(m["machine_type"] == "H" for m in filtered.json()["items"])

    assert detail_ok.status_code == 200
    d = detail_ok.json()
    assert d["id"] == 1
    assert d["machine_code"] == "MCH-L-001"
    assert d["prediction_count"] == 0
    assert d["failure_count"] == 0
    assert d["latest_prediction_at"] is None

    assert detail_missing.status_code == 404
    assert detail_invalid.status_code == 422


def test_predict_persists_healthy_and_failure_with_machine_association(db_session_factory):
    with TestClient(app) as client:
        r_ok = client.post("/api/predict", json=HEALTHY_INPUT)
        r_fail = client.post("/api/predict", json={**FAILURE_INPUT, "machine_id": 1})

        assert r_ok.status_code == 200
        assert r_fail.status_code == 200

        ok_body = r_ok.json()
        fail_body = r_fail.json()
        assert ok_body["prediction"] == "Healthy"
        assert ok_body["machine_id"] is None
        assert fail_body["prediction"] == "Failure"
        assert fail_body["machine_id"] == 1

        # Verify persisted via machine detail and prediction retrieval endpoints
        m1 = client.get("/api/machines/1")
        assert m1.status_code == 200
        assert m1.json()["prediction_count"] == 1
        assert m1.json()["failure_count"] == 1
        assert m1.json()["latest_prediction_at"] is not None

        p_fail = client.get(f"/api/predictions/{fail_body['prediction_id']}")
        assert p_fail.status_code == 200
        item = p_fail.json()
        assert item["machine_id"] == 1
        assert item["machine_code"] == "MCH-L-001"
        assert item["failure_probability"] == 0.55
        assert item["predicted_label"] == 1
        assert item["classification_threshold"] == 0.29
        assert item["model_name"] == "Random Forest"
        assert item["torque"] == 55.0

    # Verify DB rows directly
    with db_session_factory() as db:
        total = db.scalar(select(func.count()).select_from(PredictionHistory))
        assert total == 2


def test_predict_with_nonexistent_machine_id_returns_404_and_does_not_persist(db_session_factory):
    with TestClient(app) as client:
        res = client.post("/api/predict", json={**FAILURE_INPUT, "machine_id": 99999})
    assert res.status_code == 404

    with db_session_factory() as db:
        assert db.scalar(select(func.count()).select_from(PredictionHistory)) == 0


def test_predict_rolls_back_and_returns_500_when_persistence_fails(db_session_factory, monkeypatch):
    def _broken_commit():
        raise SQLAlchemyError("simulated write failure")

    with db_session_factory() as session:
        rollback_called = False
        orig_rollback = session.rollback

        def _tracked_rollback():
            nonlocal rollback_called
            rollback_called = True
            orig_rollback()

        monkeypatch.setattr(session, "commit", _broken_commit)
        monkeypatch.setattr(session, "rollback", _tracked_rollback)

        def _failing_get_db():
            yield session

        app.dependency_overrides[get_db] = _failing_get_db
        with TestClient(app) as client:
            res = client.post("/api/predict", json=FAILURE_INPUT)

        assert res.status_code == 500
        assert rollback_called is True

    with db_session_factory() as verify_db:
        assert verify_db.scalar(select(func.count()).select_from(PredictionHistory)) == 0


def test_predictions_pagination_newest_first_filtering_and_404(db_session_factory):
    base_time = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    with db_session_factory() as db:
        records = [
            PredictionHistory(
                machine_id=1 if i % 2 == 0 else 2,
                machine_type="L",
                air_temperature=298.1,
                process_temperature=308.6,
                rotational_speed=1500.0,
                torque=40.0 + i,
                tool_wear=10.0 * i,
                failure_probability=0.6 if i in (1, 3, 4) else 0.1,
                predicted_label=1 if i in (1, 3, 4) else 0,
                classification_threshold=0.29,
                model_name="Random Forest",
                predicted_at=base_time + timedelta(minutes=i),
            )
            for i in range(5)
        ]
        db.add_all(records)
        db.commit()

    with TestClient(app) as client:
        page1 = client.get("/api/predictions", params={"page": 1, "page_size": 2})
        page2 = client.get("/api/predictions", params={"page": 2, "page_size": 2})
        page3 = client.get("/api/predictions", params={"page": 3, "page_size": 2})
        filtered = client.get("/api/predictions", params={"machine_id": 1, "predicted_label": 1})
        missing = client.get("/api/predictions/99999")
        bad_page = client.get("/api/predictions", params={"page": 0})
        bad_size = client.get("/api/predictions", params={"page_size": 200})
        bad_label = client.get("/api/predictions", params={"predicted_label": 2})

    assert page1.status_code == 200
    p1 = page1.json()
    assert p1["total"] == 5
    assert p1["total_pages"] == 3
    assert p1["has_next"] is True
    assert p1["has_prev"] is False
    # Newest first: i=4 (torque 44), then i=3 (torque 43)
    assert [item["torque"] for item in p1["items"]] == [44.0, 43.0]

    assert page2.status_code == 200
    assert [item["torque"] for item in page2.json()["items"]] == [42.0, 41.0]
    assert page2.json()["has_prev"] is True
    assert page2.json()["has_next"] is True

    assert page3.status_code == 200
    assert [item["torque"] for item in page3.json()["items"]] == [40.0]
    assert page3.json()["has_next"] is False

    assert filtered.status_code == 200
    f_data = filtered.json()
    assert f_data["total"] == 1
    assert f_data["items"][0]["machine_id"] == 1
    assert f_data["items"][0]["predicted_label"] == 1

    assert missing.status_code == 404
    assert bad_page.status_code == 422
    assert bad_size.status_code == 422
    assert bad_label.status_code == 422
