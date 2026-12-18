"""Centralized logging configuration for Silent Eyes (rotating file + console)."""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with a rotating file handler and console output."""
    global _CONFIGURED
    root_logger = logging.getLogger("silent_eyes")
    if _CONFIGURED:
        return root_logger

    root_logger.setLevel(level)
    root_logger.propagate = False

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(project_root, "logs")
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(threadName)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    try:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "silent_eyes.log")
        file_handler = RotatingFileHandler(
            log_path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except Exception as exc:
        root_logger.warning(f"Could not initialize rotating log file: {exc}")

    _CONFIGURED = True
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'silent_eyes' hierarchy."""
    setup_logging()
    return logging.getLogger(f"silent_eyes.{name}")
