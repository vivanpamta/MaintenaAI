"""Application configuration with portable SQLite/PostgreSQL settings."""

from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or root .env file."""

    app_name: str = "MaintenaAI API"
    app_env: str = "development"
    database_url: str = f"sqlite:///{(REPO_ROOT / 'backend' / 'maintena.db').as_posix()}"
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    artifacts_dir: Path = REPO_ROOT / "backend" / "artifacts"
    raw_data_path: Path = REPO_ROOT / "ml" / "data" / "raw" / "ai4i2020.csv"

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("artifacts_dir", "raw_data_path", mode="before")
    @classmethod
    def resolve_repo_path(cls, value: str | Path) -> Path:
        """Resolve relative paths against the repository root."""
        path = Path(value)
        return path if path.is_absolute() else REPO_ROOT / path

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Normalize legacy postgres:// URLs for SQLAlchemy 2 + psycopg."""
        if isinstance(value, str):
            if value.startswith("postgres://"):
                return value.replace("postgres://", "postgresql+psycopg://", 1)
            if value.startswith("postgresql://"):
                return value.replace("postgresql://", "postgresql+psycopg://", 1)
        return value

    @property
    def cors_origins(self) -> list[str]:
        """Return parsed list of allowed CORS origins."""
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


settings = Settings()
