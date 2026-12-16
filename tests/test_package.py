from __future__ import annotations

import importlib
import importlib.metadata
import re

import pytest

import volengine

SUBPACKAGES = ["data", "features", "models", "validation", "backtest", "risk", "reporting", "api"]


def test_version_matches_installed_metadata():
    assert volengine.__version__ == importlib.metadata.version("volengine")
    assert re.fullmatch(r"\d+\.\d+\.\d+", volengine.__version__)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_is_importable(name):
    """The approved layout (specification, section 10.1) exists and imports cleanly."""
    module = importlib.import_module(f"volengine.{name}")
    assert module.__doc__


def test_console_script_is_registered():
    scripts = importlib.metadata.entry_points(group="console_scripts")
    matches = [ep for ep in scripts if ep.name == "volengine"]
    assert len(matches) == 1
    assert matches[0].value == "volengine.cli:main"
