"""Type-narrowing helpers for dynamic JSON / checkpoint / DuckDB values.

``isinstance(x, list)`` on an ``Any`` value narrows to ``list[Unknown]`` in Pyright strict
mode (mypy narrows to ``list[Any]``). Each guard here declares its narrowed type with
``Any`` parameters, so both checkers agree and no ``Unknown`` reaches downstream calls.
"""

from __future__ import annotations

from typing import Any, TypeGuard

import numpy as np


def is_any_dict(val: object) -> TypeGuard[dict[Any, Any]]:
  """Narrow dynamic JSON values to ``dict[Any, Any]``."""
  return isinstance(val, dict)


def is_any_list(val: object) -> TypeGuard[list[Any]]:
  """Narrow dynamic checkpoint values to ``list[Any]``."""
  return isinstance(val, list)


def is_any_seq(val: object) -> TypeGuard[list[Any] | tuple[Any, ...]]:
  """Narrow dynamic checkpoint values to ``list[Any] | tuple[Any, ...]``."""
  return isinstance(val, (list, tuple))


def is_any_array_like(val: object) -> TypeGuard[list[Any] | tuple[Any, ...] | np.ndarray[Any, Any]]:
  """Narrow dynamic cell values to a list, tuple, or ndarray with ``Any`` elements."""
  return isinstance(val, (list, tuple, np.ndarray))


def is_real_number(val: object) -> TypeGuard[int | float | np.integer[Any] | np.floating[Any]]:
  """Narrow to Python or NumPy real scalars (``bool`` is an ``int`` subclass; callers filter it first)."""
  return isinstance(val, (int, float, np.integer, np.floating))


__all__ = ["is_any_array_like", "is_any_dict", "is_any_list", "is_any_seq", "is_real_number"]
