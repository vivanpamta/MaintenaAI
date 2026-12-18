"""Focused tests for Phase 4A backend model loading and prediction API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.db.database import build_engine, build_session_factory, get_db
from backend.app.db.init_db import init_db
from backend.app.main import app
from backend.app.schemas.prediction import PredictionRequest
from backend.app.services.prediction_service import (
    EXPECTED_RAW_FEATURES,
    ModelLoadError,
    PredictionService,
)

HEALTHY_PAYLOAD = {
    "Type": "M",
    "Air temperature": 298.1,
    "Process temperature": 308.6,
    "Rotational speed": 1551,
    "Torque": 42.8,
    "Tool wear": 0,
}

FAILURE_PAYLOAD = {
    "Type": "L",
    "Air temperature": 298.1,
    "Process temperature": 308.6,
    "Rotational speed": 1408,
    "Torque": 55.0,
    "Tool wear": 210,
}


class _StubPipeline:
    """Minimal stub for deterministic threshold-boundary unit testing."""

    def __init__(self, prob: float) -> None:
        self._prob = prob

    def predict_proba(self, df) -> np.ndarray:  # noqa: ANN001
        return np.array([[1.0 - self._prob, self._prob]])


@pytest.fixture(autouse=True)
def isolated_db(tmp_path: Path):
    """Route get_db() to an isolated temporary SQLite DB for every API test."""
    db_file = tmp_path / "predict_api_test.db"
    db_engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(bind_engine=db_engine, seed=False)
    session_factory = build_session_factory(db_engine)

    def _override_get_db():
        with session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_db, None)
        db_engine.dispose()


def test_health_endpoint_preserved():
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": settings.app_name,
        "environment": settings.app_env,
    }


def test_startup_loads_model_once_and_matches_metadata():
    metadata = json.loads((settings.artifacts_dir / "model_metadata.json").read_text(encoding="utf-8"))
    with TestClient(app) as client:
        service = app.state.prediction_service
        assert isinstance(service, PredictionService)
        assert service.threshold == metadata["classification_threshold"] == 0.29
        assert service.model_name == metadata["model_name"] == "Random Forest"

        # Repeated requests reuse the exact same startup-loaded instance
        r1 = client.post("/api/predict", json=HEALTHY_PAYLOAD)
        r2 = client.post("/api/predict", json=FAILURE_PAYLOAD)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert app.state.prediction_service is service


def test_predict_healthy_and_snake_case_alias():
    with TestClient(app) as client:
        res_alias = client.post("/api/predict", json=HEALTHY_PAYLOAD)
        res_snake = client.post(
            "/api/predict",
            json={
                "machine_type": "M",
                "air_temperature": 298.1,
                "process_temperature": 308.6,
                "rotational_speed": 1551,
                "torque": 42.8,
                "tool_wear": 0,
            },
        )

    assert res_alias.status_code == 200
    assert res_snake.status_code == 200
    body = res_alias.json()
    snake_body = res_snake.json()
    assert isinstance(body["prediction_id"], int) and body["prediction_id"] > 0
    assert isinstance(snake_body["prediction_id"], int) and snake_body["prediction_id"] != body["prediction_id"]
    assert body["predicted_at"] is not None
    for key in (
        "failure_probability",
        "prediction",
        "predicted_label",
        "threshold_used",
        "model_name",
        "engineered_features",
        "interpretation",
    ):
        assert body[key] == snake_body[key]
    assert body["failure_probability"] == 0.0
    assert body["prediction"] == "Healthy"
    assert body["predicted_label"] == 0
    assert body["threshold_used"] == 0.29
    assert body["model_name"] == "Random Forest"
    assert "Healthy status predicted" in body["interpretation"]


def test_predict_failure():
    with TestClient(app) as client:
        response = client.post("/api/predict", json=FAILURE_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["failure_probability"] == 0.55
    assert body["prediction"] == "Failure"
    assert body["predicted_label"] == 1
    assert body["threshold_used"] == 0.29
    assert body["model_name"] == "Random Forest"
    assert body["engineered_features"]["temp_diff_k"] == 10.5
    assert body["engineered_features"]["power_proxy_w"] == 77440.0
    assert "Failure predicted" in body["interpretation"]


def test_threshold_application_boundary():
    req = PredictionRequest.model_validate(HEALTHY_PAYLOAD)

    at_threshold = PredictionService(
        pipeline=_StubPipeline(0.29),
        model_name="Random Forest",
        threshold=0.29,
        raw_input_features=EXPECTED_RAW_FEATURES,
    ).predict(req)
    assert at_threshold.prediction == "Failure"
    assert at_threshold.predicted_label == 1

    below_threshold = PredictionService(
        pipeline=_StubPipeline(0.2899),
        model_name="Random Forest",
        threshold=0.29,
        raw_input_features=EXPECTED_RAW_FEATURES,
    ).predict(req)
    assert below_threshold.prediction == "Healthy"
    assert below_threshold.predicted_label == 0


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Missing required feature
        {k: v for k, v in HEALTHY_PAYLOAD.items() if k != "Torque"},
        # Extra unexpected field
        {**HEALTHY_PAYLOAD, "TWF": 1},
        # Invalid machine types
        {**HEALTHY_PAYLOAD, "Type": "X"},
        {**HEALTHY_PAYLOAD, "Type": "l"},
        {**HEALTHY_PAYLOAD, "Type": ""},
        # Non-numeric / boolean / invalid numeric ranges
        {**HEALTHY_PAYLOAD, "Torque": "invalid"},
        {**HEALTHY_PAYLOAD, "Torque": True},
        {**HEALTHY_PAYLOAD, "Torque": -1.0},
        {**HEALTHY_PAYLOAD, "Tool wear": -5},
        {**HEALTHY_PAYLOAD, "Air temperature": 0},
        {**HEALTHY_PAYLOAD, "Rotational speed": -100},
        # Non-finite string representations
        {**HEALTHY_PAYLOAD, "Torque": "NaN"},
        {**HEALTHY_PAYLOAD, "Torque": "inf"},
        {**HEALTHY_PAYLOAD, "Air temperature": "-Infinity"},
    ],
)
def test_validation_rejects_invalid_inputs(bad_payload: dict):
    with TestClient(app) as client:
        response = client.post("/api/predict", json=bad_payload)
    assert response.status_code == 422


def test_validation_rejects_raw_json_nan_and_infinity():
    raw_nan = (
        '{"Type": "M", "Air temperature": NaN, "Process temperature": 308.6, '
        '"Rotational speed": 1551, "Torque": 42.8, "Tool wear": 0}'
    )
    raw_inf = (
        '{"Type": "M", "Air temperature": 298.1, "Process temperature": Infinity, '
        '"Rotational speed": 1551, "Torque": 42.8, "Tool wear": 0}'
    )
    with TestClient(app) as client:
        r_nan = client.post("/api/predict", content=raw_nan, headers={"Content-Type": "application/json"})
        r_inf = client.post("/api/predict", content=raw_inf, headers={"Content-Type": "application/json"})
    assert r_nan.status_code == 422
    assert r_inf.status_code == 422


def test_missing_or_corrupt_artifact_and_metadata_fail_clearly(tmp_path: Path, monkeypatch):
    # Missing files
    with pytest.raises(ModelLoadError, match="Model artifact not found"):
        PredictionService.from_artifacts(tmp_path)

    # Corrupt metadata JSON
    (tmp_path / "best_model.joblib").write_bytes(b"placeholder")
    (tmp_path / "model_metadata.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Failed to parse model metadata JSON"):
        PredictionService.from_artifacts(tmp_path)

    # Valid metadata but corrupt joblib
    valid_meta = json.loads((settings.artifacts_dir / "model_metadata.json").read_text(encoding="utf-8"))
    (tmp_path / "model_metadata.json").write_text(json.dumps(valid_meta), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Failed to load joblib model artifact"):
        PredictionService.from_artifacts(tmp_path)

    # Startup fails cleanly if configured artifacts_dir is missing
    empty_dir = tmp_path / "missing_artifacts"
    empty_dir.mkdir()
    monkeypatch.setattr(settings, "artifacts_dir", empty_dir)
    with pytest.raises(ModelLoadError):
        with TestClient(app):
            pass
