"""Volatility Forecasting & Risk Targeting Engine.

The design is frozen in ``docs/SPECIFICATION.md``. Progress is tracked in
``PROJECT_STATE.md``.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("volengine")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0+uninstalled"

__all__ = ["__version__"]
