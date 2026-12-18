"""Logging service built on loguru.

Import :data:`logger` and log as usual — no manual setup is needed::

    from services.logger_service import logger

    logger.info("server started")

Logs are written to a rotating file under ``logs/`` only — the terminal is
reserved for the rich TUI. File level can be raised at runtime, e.g.::

    $env:LOG_LEVEL = "INFO"   # PowerShell
    uv run main.py
"""

from __future__ import annotations

import os
from pathlib import Path

from loguru import logger
from dotenv import load_dotenv
load_dotenv()

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = LOG_DIR / "coding-agent.log"

LOG_LEVEL = os.getenv("LOG_LEVEL", "DEBUG").upper()

LOG_DIR.mkdir(parents=True, exist_ok=True)

# Drop the default stderr sink — the console belongs to the TUI.
logger.remove()

logger.add(
    LOG_FILE,
    level=LOG_LEVEL,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{line} | {message}",
    rotation="10 MB",
    retention="14 days",
    compression="zip",
    encoding="utf-8",
    colorize=False,
    enqueue=True,
)

__all__ = ["logger"]
