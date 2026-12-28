"""Connecting to the database and bringing its tables up to date."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine

from fabric.config import PROJECT_ROOT, Settings


def connect(settings: Settings) -> Engine:
    return create_engine(settings.db_url(), pool_pre_ping=True)


def migrate(engine: Engine) -> None:
    config = Config(PROJECT_ROOT / "alembic.ini")
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


def make_password(folder: Path, readable_by: int) -> bool:
    """A random database password on first start, as a file only. Never printed or replaced."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "db_password"
    missing = not file.is_file() or not file.read_text(encoding="utf-8").strip()
    if missing:
        file.touch(mode=0o600)  # private from the first moment
        file.write_text(secrets.token_urlsafe(24), encoding="utf-8")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        # In the container, on Linux: for the folder's owner and the app's group only.
        os.chown(file, folder.stat().st_uid, readable_by)
        file.chmod(0o640)
    return missing
