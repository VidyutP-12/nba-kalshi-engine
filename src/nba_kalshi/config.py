"""Project settings, loaded from environment variables and an optional .env file.

Why a settings module?
    Values that differ between machines (where to store data, secrets, how
    fast to make requests) should never be hardcoded in the code. We read
    them from the environment instead, and fall back to sensible defaults.
    Every other module asks ``load_settings()`` instead of reading
    ``os.environ`` itself, so there is exactly one place to look.

Where values come from, in priority order:
    1. Real environment variables (e.g. set in the terminal)
    2. The project's ``.env`` file (git-ignored, your machine only)
    3. The defaults below
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# The project root is three folders up from this file:
# src/nba_kalshi/config.py -> src/nba_kalshi -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """All configurable values for the project. ``frozen`` makes it read-only."""

    data_dir: Path
    nba_request_delay_seconds: float
    log_level: str

    @property
    def db_path(self) -> Path:
        """Location of the SQLite database file."""
        return self.data_dir / "nba_kalshi.sqlite"

    @property
    def raw_cache_dir(self) -> Path:
        """Folder where raw API responses are saved before parsing."""
        return self.data_dir / "raw"


def load_settings(env_file: Path | None = None) -> Settings:
    """Read settings from the environment (and .env), applying defaults.

    Args:
        env_file: Path to a .env file. Defaults to ``<project root>/.env``.
            A missing .env file is fine; defaults are used.

    Raises:
        ValueError: if a value is present but invalid (e.g. a negative delay).
    """
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

    data_dir = Path(os.getenv("DATA_DIR", "data"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    delay_text = os.getenv("NBA_REQUEST_DELAY_SECONDS", "1.0")
    try:
        delay = float(delay_text)
    except ValueError:
        raise ValueError(f"NBA_REQUEST_DELAY_SECONDS must be a number, got {delay_text!r}") from None
    if delay < 0:
        raise ValueError(f"NBA_REQUEST_DELAY_SECONDS must be >= 0, got {delay}")

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()

    return Settings(data_dir=data_dir, nba_request_delay_seconds=delay, log_level=log_level)
