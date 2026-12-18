"""Pytest configuration: log the outcome of each individual test."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def pytest_runtest_logreport(report):
    if report.when == "call":
        name = report.nodeid
        if report.passed:
            logger.info("PASSED %s", name)
        elif report.failed:
            logger.error("FAILED %s", name)
        elif report.skipped:
            logger.warning("SKIPPED %s", name)
