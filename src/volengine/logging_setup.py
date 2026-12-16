"""Logging configuration for the package.

All modules log through children of the ``volengine`` logger
(``logging.getLogger(__name__)``). :func:`setup_logging` is the only place
handlers are attached. Library code never calls it; the CLI does.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

LOGGER_NAME = "volengine"
_FORMAT = "%(asctime)sZ %(levelname)-8s %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> logging.Logger:
    """Configure the ``volengine`` logger and return it.

    Console output goes to stderr so that stdout stays clean for command output.
    Timestamps are UTC. Calling this again replaces the previous handlers, so it
    is safe to call more than once.
    """
    level_name = level.upper()
    if level_name not in LEVELS:
        raise ValueError(f"unknown log level {level!r}; expected one of {', '.join(LEVELS)}")

    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)
    formatter.converter = time.gmtime

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(level_name)
    # Do not also emit through the root logger: avoids duplicate lines when the
    # host application (or a notebook) has configured root handlers of its own.
    logger.propagate = False
    return logger
