"""Application settings, read from environment variables (see .env.example).

Every tunable number of the running app lives here, so it can be explained and changed in one
place. The limits that belong to a trained model are saved next to it, in models/finder.json.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Files ----------------------------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"  # downloaded photos and what is made from them
    models_dir: Path = PROJECT_ROOT / "models"  # the finished models, committed
    reports_dir: Path = PROJECT_ROOT / "reports"
    runs_dir: Path = PROJECT_ROOT / "runs"  # training runs (git-ignored)
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"  # photos sent to the app

    # --- Database -------------------------------------------------------------------------------
    # Not "localhost": Windows tries IPv6 first, which costs two seconds per connection.
    db_host: str = "127.0.0.1"
    db_port: int = 5438
    db_name: str = "fabric"
    db_user: str = "fabric"
    db_password: SecretStr | None = None  # or a file named db_password in secrets_dir
    secrets_dir: Path = PROJECT_ROOT / "secrets"

    # --- Photos ---------------------------------------------------------------------------------
    max_upload_mb: int = 15
    # A photo is refused before the model sees it when it is too dark, too bright or too blurred.
    darkest_ok: float = 35.0  # average brightness, 0 to 255
    brightest_ok: float = 245.0
    least_sharp_ok: float = 4.0  # see fabric/quality.py

    log_level: str = "INFO"

    def password(self) -> str:
        if self.db_password is not None:
            return self.db_password.get_secret_value()
        file = self.secrets_dir / "db_password"
        if not file.is_file():
            raise RuntimeError(
                "No database password. Start the database with `docker compose up -d postgres`: "
                "the password is made on first start."
            )
        return file.read_text(encoding="utf-8").strip()

    def db_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self.password(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
