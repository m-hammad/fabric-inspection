"""Made-up suppliers and lots. Nothing here is a real company; the same seed gives the same data."""

from __future__ import annotations

import random
from datetime import date, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from fabric.erp.schema import Lot, Supplier

SUPPLIERS = (
    ("Marigold Weaving", "Faisalabad"),
    ("Riverside Knitwear", "Lahore"),
    ("Saddle Hill Looms", "Faisalabad"),
    ("Blue Heron Textiles", "Karachi"),
    ("Chenab Bend Fabrics", "Multan"),
)
CLOTHS = {
    "Marigold Weaving": ("Cotton twill 20x16", "Cotton poplin 40x40"),
    "Riverside Knitwear": ("Single jersey 180 g", "Rib 1x1 220 g", "Fleece 280 g"),
    "Saddle Hill Looms": ("Canvas 10x10", "Cotton twill 20x16"),
    "Blue Heron Textiles": ("Denim 11 oz", "Cotton poplin 40x40"),
    "Chenab Bend Fabrics": ("Single jersey 160 g", "Interlock 200 g"),
}
PEOPLE = ("Sana, inspection", "Imran, inspection", "Rubina, mending")


def seed_lots(session: Session, *, today: date, count: int = 24, seed: int = 7) -> int:
    """Adds the lots when there are none yet. Returns how many were added."""
    if session.scalar(select(Lot.id).limit(1)):
        return 0
    rng = random.Random(seed)
    suppliers = {name: Supplier(name=name, city=city) for name, city in SUPPLIERS}
    session.add_all(suppliers.values())
    for i in range(count):
        supplier = rng.choice(list(suppliers))
        received = today - timedelta(days=round((count - i) * 1.6))
        rolls = rng.randint(4, 14)
        session.add(
            Lot(
                number=f"L-{received:%y%m}-{101 + i}",
                supplier=suppliers[supplier],
                cloth=rng.choice(CLOTHS[supplier]),
                rolls=rolls,
                metres=rolls * rng.randrange(80, 141, 5),
                received_on=received,
            )
        )
    session.flush()
    return count
