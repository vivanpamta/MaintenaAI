"""Health check endpoints."""

from fastapi import APIRouter

from backend.app.core.config import settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return basic service availability status."""
    return {
        "status": "ok",
        "service": settings.app_name,
        "environment": settings.app_env,
    }
