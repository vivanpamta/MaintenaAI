"""Deterministic, idempotent development seed data for registered machines."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.db.models import Machine

DEFAULT_SEED_MACHINES: tuple[dict[str, str], ...] = (
    {
        "machine_code": "MCH-L-001",
        "name": "CNC Milling Unit L-01",
        "machine_type": "L",
    },
    {
        "machine_code": "MCH-L-002",
        "name": "Lathe Spindle L-02",
        "machine_type": "L",
    },
    {
        "machine_code": "MCH-M-001",
        "name": "Precision Mill M-01",
        "machine_type": "M",
    },
    {
        "machine_code": "MCH-M-002",
        "name": "Vertical Machining Center M-02",
        "machine_type": "M",
    },
    {
        "machine_code": "MCH-H-001",
        "name": "Heavy-Duty 5-Axis Mill H-01",
        "machine_type": "H",
    },
    {
        "machine_code": "MCH-H-002",
        "name": "High-Tolerance Rotor Mill H-02",
        "machine_type": "H",
    },
)


def seed_machines(db: Session) -> dict[str, int]:
    """Insert deterministic development machines without duplicating existing records.

    Never fabricates or inserts PredictionHistory rows.
    """
    existing_codes = set(db.scalars(select(Machine.machine_code)).all())

    inserted = 0
    skipped = 0
    for item in DEFAULT_SEED_MACHINES:
        if item["machine_code"] in existing_codes:
            skipped += 1
            continue
        db.add(
            Machine(
                machine_code=item["machine_code"],
                name=item["name"],
                machine_type=item["machine_type"],
                is_seed=True,
            )
        )
        inserted += 1

    if inserted > 0:
        db.commit()

    total = int(db.scalar(select(func.count()).select_from(Machine)) or 0)
    return {"inserted": inserted, "skipped": skipped, "total_machines": total}
