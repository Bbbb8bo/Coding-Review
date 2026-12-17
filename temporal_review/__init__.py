"""Portable bootstrap helpers for the temporal review project.

Top-level helpers are exposed lazily so ``python -m temporal_review.bootstrap``
does not import the module twice.
"""

from __future__ import annotations

from typing import Any

_EXPORTS = {"ConfigError", "load_config", "validate_config"}
__all__ = ["ConfigError", "load_config", "validate_config"]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import bootstrap

    return getattr(bootstrap, name)
