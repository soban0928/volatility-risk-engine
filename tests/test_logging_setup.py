from __future__ import annotations

import logging

import pytest

from volengine.logging_setup import LOGGER_NAME, setup_logging


@pytest.fixture(autouse=True)
def _restore_logger():
    """Leave the package logger as we found it so tests do not affect each other."""
    logger = logging.getLogger(LOGGER_NAME)
    saved = (list(logger.handlers), logger.level, logger.propagate)
    yield
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    for handler in saved[0]:
        logger.addHandler(handler)
    logger.setLevel(saved[1])
    logger.propagate = saved[2]


def test_returns_package_logger_at_requested_level():
    logger = setup_logging("debug")
    assert logger.name == LOGGER_NAME
    assert logger.level == logging.DEBUG
    assert logger.propagate is False


def test_repeated_calls_do_not_stack_handlers(tmp_path):
    setup_logging("INFO", tmp_path / "run.log")
    logger = setup_logging("INFO", tmp_path / "run.log")
    assert len(logger.handlers) == 2  # console + file, not four
    logger = setup_logging("INFO")
    assert len(logger.handlers) == 1


def test_console_output_goes_to_stderr_not_stdout(capsys):
    setup_logging("INFO")
    logging.getLogger(f"{LOGGER_NAME}.some.module").info("hello from a child logger")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "hello from a child logger" in captured.err
    assert "INFO" in captured.err
    assert f"{LOGGER_NAME}.some.module" in captured.err


def test_level_filters_messages(capsys):
    setup_logging("WARNING")
    log = logging.getLogger(f"{LOGGER_NAME}.x")
    log.info("quiet")
    log.warning("loud")
    err = capsys.readouterr().err
    assert "quiet" not in err
    assert "loud" in err


def test_file_handler_writes_and_creates_parent_dirs(tmp_path):
    log_path = tmp_path / "nested" / "dir" / "run.log"
    logger = setup_logging("INFO", log_path)
    logger.info("written to file")
    for handler in logger.handlers:
        handler.flush()
    text = log_path.read_text(encoding="utf-8")
    assert "written to file" in text
    assert "Z INFO" in text  # UTC marker precedes the level


def test_unknown_level_is_rejected():
    with pytest.raises(ValueError, match="unknown log level"):
        setup_logging("LOUD")
