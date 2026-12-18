"""Explicit, idempotent database table creation and machine seeding."""

from __future__ import annotations

import argparse
from typing import Any

from sqlalchemy import Engine

from backend.app.db import models  # noqa: F401  Ensure ORM models are registered on Base.metadata
from backend.app.db.database import Base, build_session_factory, engine
from backend.app.db.seed import seed_machines


def init_db(bind_engine: Engine | None = None, seed: bool = True) -> dict[str, Any]:
    """Create database tables safely without deleting existing data."""
    target_engine = bind_engine or engine
    Base.metadata.create_all(bind=target_engine)

    seed_result: dict[str, int] | None = None
    if seed:
        session_factory = build_session_factory(target_engine)
        with session_factory() as db:
            seed_result = seed_machines(db)

    return {
        "tables": sorted(Base.metadata.tables.keys()),
        "seed_result": seed_result,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Initialize MaintenaAI database tables.")
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="Create tables only without inserting development seed machines.",
    )
    return parser.parse_args()


def main() -> None:
    """Run explicit database initialization from CLI."""
    args = parse_args()
    result = init_db(seed=not args.no_seed)
    print(f"Initialized tables: {result['tables']}")
    if result["seed_result"] is not None:
        print(f"Seed summary:       {result['seed_result']}")


if __name__ == "__main__":
    main()
