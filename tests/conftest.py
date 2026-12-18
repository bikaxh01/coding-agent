"""Pytest configuration: log the outcome of each individual test."""

from __future__ import annotations

from services.logger_service import logger


def pytest_runtest_logreport(report):
    if report.when == "call":
        name = report.nodeid
        if report.passed:
            logger.info("PASSED {}", name)
        elif report.failed:
            logger.error("FAILED {}", name)
        elif report.skipped:
            logger.warning("SKIPPED {}", name)
