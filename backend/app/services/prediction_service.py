"""Reusable ML artifact loader and prediction service."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from backend.app.schemas.prediction import PredictionRequest, PredictionResponse

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_RAW_FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]


class ModelLoadError(RuntimeError):
    """Raised when the serialized ML pipeline or its metadata cannot be loaded."""


def _ensure_repo_importable() -> None:
    """Ensure repository root is on sys.path so ml.* pipeline transformers resolve."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


class PredictionService:
    """Encapsulates loaded ML pipeline, metadata threshold, and inference logic."""

    def __init__(
        self,
        pipeline: Any,
        model_name: str,
        threshold: float,
        raw_input_features: list[str],
    ) -> None:
        if not hasattr(pipeline, "predict_proba"):
            raise ModelLoadError("Loaded model object does not implement predict_proba().")
        if not (0.0 < threshold < 1.0) or not math.isfinite(threshold):
            raise ModelLoadError(f"Invalid classification threshold in metadata: {threshold}")
        if raw_input_features != EXPECTED_RAW_FEATURES:
            raise ModelLoadError(
                f"Metadata raw_input_features {raw_input_features} do not match expected {EXPECTED_RAW_FEATURES}."
            )

        self.pipeline = pipeline
        self.model_name = model_name
        self.threshold = float(threshold)
        self.raw_input_features = list(raw_input_features)

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path) -> "PredictionService":
        """Load the finalized joblib pipeline and metadata JSON once at startup."""
        _ensure_repo_importable()

        artifact_path = artifacts_dir / "best_model.joblib"
        metadata_path = artifacts_dir / "model_metadata.json"

        if not artifact_path.exists():
            raise ModelLoadError(f"Model artifact not found: {artifact_path}")
        if not metadata_path.exists():
            raise ModelLoadError(f"Model metadata not found: {metadata_path}")

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelLoadError(f"Failed to parse model metadata JSON: {exc}") from exc

        try:
            threshold = float(metadata["classification_threshold"])
            model_name = str(metadata["model_name"]).strip()
            raw_features = list(metadata["features"]["raw_input_features"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelLoadError(f"Model metadata is missing required fields: {exc}") from exc

        if not model_name:
            raise ModelLoadError("Model metadata 'model_name' cannot be empty.")

        try:
            pipeline = joblib.load(artifact_path)
        except Exception as exc:
            raise ModelLoadError(f"Failed to load joblib model artifact: {exc}") from exc

        return cls(
            pipeline=pipeline,
            model_name=model_name,
            threshold=threshold,
            raw_input_features=raw_features,
        )

    def _build_input_frame(self, payload: PredictionRequest) -> pd.DataFrame:
        """Map validated API input into a single-row DataFrame matching training columns."""
        row = {
            "Type": payload.machine_type,
            "Air temperature": float(payload.air_temperature),
            "Process temperature": float(payload.process_temperature),
            "Rotational speed": float(payload.rotational_speed),
            "Torque": float(payload.torque),
            "Tool wear": float(payload.tool_wear),
        }
        return pd.DataFrame([row], columns=self.raw_input_features)

    @staticmethod
    def _build_interpretation(
        probability: float,
        threshold: float,
        prediction: str,
        temp_diff_k: float,
        power_proxy_w: float,
        payload: PredictionRequest,
    ) -> str:
        """Generate a concise, factual interpretation of the prediction output."""
        if prediction == "Failure":
            return (
                f"Failure predicted: estimated failure probability ({probability:.4f}) meets or exceeds "
                f"the decision threshold ({threshold:.4f}). Inspect machine Type {payload.machine_type} "
                f"(torque={payload.torque:.1f} Nm, speed={payload.rotational_speed:.0f} rpm, "
                f"tool wear={payload.tool_wear:.0f} min, temp_diff={temp_diff_k:.2f} K, "
                f"power_proxy={power_proxy_w:.0f})."
            )
        return (
            f"Healthy status predicted: estimated failure probability ({probability:.4f}) is below "
            f"the decision threshold ({threshold:.4f}) under current operating inputs "
            f"(Type {payload.machine_type}, temp_diff={temp_diff_k:.2f} K, power_proxy={power_proxy_w:.0f})."
        )

    def predict(self, payload: PredictionRequest) -> PredictionResponse:
        """Run inference for a validated machine sensor payload."""
        input_df = self._build_input_frame(payload)
        probs = self.pipeline.predict_proba(input_df)
        probability = float(probs[0, 1])

        if not math.isfinite(probability):
            raise RuntimeError("Model returned a non-finite probability.")

        predicted_label = 1 if probability >= self.threshold else 0
        prediction = "Failure" if predicted_label == 1 else "Healthy"

        temp_diff_k = round(payload.process_temperature - payload.air_temperature, 4)
        power_proxy_w = round(payload.torque * payload.rotational_speed, 4)

        interpretation = self._build_interpretation(
            probability=probability,
            threshold=self.threshold,
            prediction=prediction,
            temp_diff_k=temp_diff_k,
            power_proxy_w=power_proxy_w,
            payload=payload,
        )

        return PredictionResponse(
            failure_probability=round(probability, 6),
            prediction=prediction,
            predicted_label=predicted_label,
            threshold_used=self.threshold,
            model_name=self.model_name,
            engineered_features={
                "temp_diff_k": temp_diff_k,
                "power_proxy_w": power_proxy_w,
            },
            interpretation=interpretation,
        )
