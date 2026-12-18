"""MaintenaAI FastAPI application entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import math
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes.analytics import reference_router
from backend.app.api.routes.analytics import router as analytics_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.machines import router as machines_router
from backend.app.api.routes.predict import router as predict_router
from backend.app.api.routes.predictions import router as predictions_router
from backend.app.core.config import settings
from backend.app.services.prediction_service import PredictionService


def _sanitize_non_finite(value: Any) -> Any:
    """Convert non-finite floats so FastAPI 422 responses serialize safely to JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_non_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_non_finite(v) for v in value]
    return value


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the finalized ML pipeline once on startup."""
    app.state.prediction_service = PredictionService.from_artifacts(settings.artifacts_dir)
    try:
        yield
    finally:
        app.state.prediction_service = None


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="AI-Powered Predictive Maintenance System API",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return HTTP 422 safely even when invalid payloads contain NaN or Infinity."""
    safe_errors = jsonable_encoder(_sanitize_non_finite(exc.errors()))
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": safe_errors},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api")
app.include_router(predict_router, prefix="/api")
app.include_router(machines_router, prefix="/api")
app.include_router(predictions_router, prefix="/api")
app.include_router(analytics_router, prefix="/api")
app.include_router(reference_router, prefix="/api")
