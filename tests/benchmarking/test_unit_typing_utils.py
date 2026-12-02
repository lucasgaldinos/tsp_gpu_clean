"""Unit tests for the type-narrowing guards and the cell comparison that relies on them."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarking.analysis.cohort import extract_entry_size
from benchmarking.database.validate_consistency import _is_scalar_na, _values_equal
from benchmarking.typing_utils import (
  is_any_array_like,
  is_any_dict,
  is_any_list,
  is_any_seq,
  is_real_number,
)


@pytest.mark.parametrize(
  ("guard", "accepted", "rejected"),
  [
    (is_any_dict, [{}, {"a": 1}], [[], (), None, "x"]),
    (is_any_list, [[], [1, 2]], [(), np.zeros(2), {}, None]),
    (is_any_seq, [[], (1,)], [np.zeros(2), {}, "ab", None]),
    (is_any_array_like, [[], (1,), np.zeros(2)], [{}, "ab", 3, None]),
    (is_real_number, [1, 2.5, np.int64(3), np.float32(1.5)], ["1", None, [1], 1j]),
  ],
)
def test_guards_match_their_declared_runtime_type(
  guard: object, accepted: list[object], rejected: list[object]
) -> None:
  """WHAT: each TypeGuard returns True exactly for the runtime types it declares."""
  assert callable(guard)
  assert all(guard(v) for v in accepted)
  assert not any(guard(v) for v in rejected)


@pytest.mark.parametrize(
  ("a", "b", "expected"),
  [
    (None, float("nan"), True),
    (None, 1.0, False),
    ([1.0, 2.0], np.array([1.0, 2.0]), True),
    ([1.0, 2.0], [1.0, 2.0, 3.0], False),
    ([[1.0], [2.0]], [[1.0], [2.0 + 1e-12]], True),
    (True, 1, False),
    (True, True, True),
    (np.int64(5), 5.0, True),
    (1.0, 1.0 + 1e-3, False),
    ("abc", "abc", True),
    ("abc", "abd", False),
  ],
)
def test_values_equal_handles_scalars_nulls_and_sequences(a: object, b: object, expected: bool) -> None:
  """WHAT: `_values_equal` treats NULL==NaN, lists==ndarrays, and never conflates bool with int."""
  assert _values_equal(a, b) is expected


def test_is_scalar_na_never_raises_on_containers() -> None:
  """WHAT: containers are never NA, even when they hold NaN."""
  assert _is_scalar_na([float("nan")]) is False
  assert _is_scalar_na(np.array([np.nan])) is False
  assert _is_scalar_na(float("nan")) is True


def test_extract_entry_size_prefers_size_then_metadata_and_rejects_invalid() -> None:
  """WHAT: `extract_entry_size` falls back from `dimension` to `size` and rejects non-finite or non-positive values."""
  assert extract_entry_size({"problem_size": 52}) == 52
  assert extract_entry_size({"problem_metadata": {"dimension": 0, "size": 7}}) == 7
  assert extract_entry_size({"problem_metadata": {"dimension": float("nan")}}) is None
  assert extract_entry_size({"problem_size": True}) is None
  assert extract_entry_size({}) is None
