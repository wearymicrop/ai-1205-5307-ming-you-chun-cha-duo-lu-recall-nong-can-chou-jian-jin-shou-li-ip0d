"""Compatibility alias package for :mod:`tea_batch_recall.spring_roster`.

The canonical implementation lives in ``spring_roster``; this alias keeps
alternative feature-package naming used by scenario/audit callers working,
including dotted submodule imports (``...spring_tea_roster.contracts``).
"""

from __future__ import annotations

import importlib
import sys as _sys

_REAL_PACKAGE = "tea_batch_recall.spring_roster"
_ALIASED_SUBMODULES = ("contracts", "roster_planner", "service", "audit")

for _submodule in _ALIASED_SUBMODULES:
    _sys.modules[f"{__name__}.{_submodule}"] = importlib.import_module(
        f"{_REAL_PACKAGE}.{_submodule}"
    )

from tea_batch_recall.spring_roster import __all__ as _ALL  # noqa: E402
from tea_batch_recall.spring_roster import *  # noqa: E402,F401,F403

__all__ = list(_ALL)
