"""One-call logging configuration for scripts.

Why logging instead of print()?
    - Every line gets a timestamp, a level (DEBUG/INFO/WARNING/ERROR) and
      the module that wrote it, so you can tell what happened and when.
    - You can turn detail up or down (LOG_LEVEL=DEBUG) without editing code.
    - Logs also go to a file, so you can read what a long download did after
      the terminal is closed.

Library modules only do ``logger = logging.getLogger(__name__)`` and call
``logger.info(...)``. Only scripts (the entry points) call
``configure_logging`` once at startup.
"""

from __future__ import annotations

import logging
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Send log messages to the terminal (and optionally a file)."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format=LOG_FORMAT, handlers=handlers, force=True)
    # nba_api's HTTP library is very chatty at DEBUG; keep it quiet.
    logging.getLogger("urllib3").setLevel(logging.WARNING)
