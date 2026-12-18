"""Logging service built on loguru.

Import :data:`logger` and log as usual — no manual setup is needed::

    from services.logger_service import logger

    logger.info("server started")

Logs are written to the console and to a rotating file under ``logs/``.

The console level can be raised at runtime, e.g.::

    $env:LOG_LEVEL = "DEBUG"   # PowerShell
    uv run main.py
"""

from __future__ import annotations

from json import load
import os
import sys
from pathlib import Path

from loguru import logger
from dotenv import load_dotenv
load_dotenv()

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = LOG_DIR / "coding-agent.log"

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

LOG_DIR.mkdir(parents=True, exist_ok=True)

# Drop the default stderr sink and install our own (avoid double logging).
logger.remove()

logger.add(
    sys.stderr,
    level=LOG_LEVEL,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level:<8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    ),
    colorize=True,
)

logger.add(
    LOG_FILE,
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{line} | {message}",
    rotation="10 MB",
    retention="14 days",
    compression="zip",
    encoding="utf-8",
    colorize=False,
    enqueue=True,
)

__all__ = ["logger"]
