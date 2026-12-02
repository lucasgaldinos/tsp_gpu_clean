"""Unit tests for the once-per-process kernel request in `strip_depot_delimiters` (`BUG-142`).

`GiantTourEncodeStep.run` calls `strip_depot_delimiters` once per generation inside the timed
`decoding` phase, so a per-call `load_kernel` lookup (`.cu` hash plus `.cuh` stats) was part of the
measured time. The getter is cached like every strategy's `self._kernel`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from algorithms.strategies.decoding import delimiter_ops
from protocols.backend import cupy_backend
from utils.gpu_helpers import load_kernel


@pytest.fixture(autouse=True)
def _fresh_kernel_cache() -> Any:
  """Clear the cached getter before and after each test so the result is order-independent."""
  delimiter_ops._strip_kernel.cache_clear()
  yield
  delimiter_ops._strip_kernel.cache_clear()


@pytest.mark.gpu
def test_strip_depot_delimiters_requests_the_kernel_once_for_many_gpu_calls(monkeypatch: pytest.MonkeyPatch) -> None:
  """WHAT: N GPU calls to `strip_depot_delimiters` call `load_kernel` exactly once.

  WHY: the lookup sat inside the timed `decoding` phase (43-71% of the call), so a regression that
  moves it back into the per-call path is a measurable slowdown that no result comparison would see.

  EXPECTED: one `load_kernel` request for `vrp_split.cu` / `strip_depot_delimiters_kernel`, and every
  call still returns the customers in order.
  """
  cp = cupy_backend()
  if cp is None:
    pytest.skip("CuPy is not importable")

  requests: list[tuple[str, str]] = []
  real_load_kernel = load_kernel

  def counting_load_kernel(kernel_filename: str, kernel_function_name: str, caller_file: str) -> Any:
    requests.append((kernel_filename, kernel_function_name))
    return real_load_kernel(kernel_filename, kernel_function_name, caller_file)

  monkeypatch.setattr(delimiter_ops, "load_kernel", counting_load_kernel)

  routes = cp.asarray(np.array([[0, 3, 1, 0, 2, 0, 0], [0, 2, 0, 3, 1, 0, 0]], dtype=np.int32))
  for _ in range(5):
    out = delimiter_ops.strip_depot_delimiters(routes, 3)
    assert cp.asnumpy(out).tolist() == [[3, 1, 2], [2, 3, 1]]

  assert requests == [("vrp_split.cu", "strip_depot_delimiters_kernel")]


def test_strip_depot_delimiters_cpu_path_never_requests_the_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
  """WHAT: NumPy inputs never reach `load_kernel`.

  WHY: the CPU path must stay free of any GPU dependency.

  EXPECTED: zero `load_kernel` requests and the stripped customers in order.
  """
  requests: list[str] = []

  def failing_load_kernel(kernel_filename: str, kernel_function_name: str, caller_file: str) -> Any:
    requests.append(kernel_filename)
    raise AssertionError("CPU path must not request a kernel")

  monkeypatch.setattr(delimiter_ops, "load_kernel", failing_load_kernel)

  out = delimiter_ops.strip_depot_delimiters(np.array([[0, 3, 1, 0, 2, 0]], dtype=np.int32), 3)

  assert out.tolist() == [[3, 1, 2]]
  assert requests == []
