"""The test database runs in memory: `docker compose up -d --wait test-db`."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from pydantic import SecretStr
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from fabric.config import Settings
from fabric.erp.db import migrate
from fabric.erp.schema import Base, Lot, Supplier
from fabric.inspector import Limits, Look, as_mark
from fabric.regions import find_regions


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return Settings(
        _env_file=None,
        db_port=5439,
        db_password=SecretStr("test-only"),
        uploads_dir=tmp_path_factory.mktemp("uploads"),
        reports_dir=tmp_path_factory.mktemp("reports"),
    )


@pytest.fixture(scope="session")
def engine(test_settings: Settings) -> Iterator[Engine]:
    made = create_engine(test_settings.db_url())
    try:
        with made.begin() as connection:
            connection.execute(text("DROP SCHEMA public CASCADE"))
            connection.execute(text("CREATE SCHEMA public"))
    except OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("the test database isn't running: docker compose up -d --wait test-db")
    migrate(made)
    yield made
    made.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    with engine.begin() as connection:
        names = ", ".join(table.name for table in Base.metadata.sorted_tables)
        connection.execute(text(f"TRUNCATE {names} RESTART IDENTITY CASCADE"))
    with Session(engine, expire_on_commit=False) as opened:
        yield opened


@pytest.fixture
def lot(session: Session) -> Lot:
    from datetime import date

    made = Lot(
        number="L-2612-101",
        supplier=Supplier(name="Marigold Weaving", city="Faisalabad"),
        cloth="Cotton twill",
        rolls=6,
        metres=600,
        received_on=date(2026, 12, 1),
    )
    session.add(made)
    session.commit()
    return made


class DarkSpots:
    """Stands in for the model: every dark place is an oil spot. `certainty` is what it claims."""

    limits = Limits("test-1", ("Hole", "Oil Spot"), 768, 0.5, 0.6, 0.0005)

    def __init__(self, certainty: float = 0.9) -> None:
        self.certainty = certainty

    def look(self, photo: np.ndarray) -> Look:
        dark = (photo.mean(axis=2) < 50).astype(np.float32)
        names = np.stack([dark * 0 + 1 - self.certainty, dark * 0 + self.certainty])
        regions = find_regions(dark, 0.5, name_maps=names, names=self.limits.names)
        return Look(regions, [as_mark(r, self.limits) for r in regions], 0.1)


@pytest.fixture
def photo_file(tmp_path: Path):
    """Writes a drawn photo as a JPEG and returns its bytes."""
    from fabric.pixels import save_jpeg

    def make(photo: np.ndarray) -> bytes:
        save_jpeg(photo, tmp_path / "photo.jpg", quality=95)
        return (tmp_path / "photo.jpg").read_bytes()

    return make
