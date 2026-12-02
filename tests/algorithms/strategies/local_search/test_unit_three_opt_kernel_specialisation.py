"""Compile-time specialisation of the 3-opt kernels by `skip_redundant_two_opt_cases` (`DP18-5`)."""

from __future__ import annotations

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchGPUTourThreeOpt
from data_models.problem import Problem
from protocols.backend import require_gpu
from protocols.problem_context import ProblemContext
from utils.gpu_helpers import _compile_kernel_cached


@pytest.mark.gpu
def test_kernel_specialisations_are_compiled_once_per_flag_value() -> None:
  """WHAT: `_compile_kernel_cached.cache_info().currsize` across repeated calls for each flag value.

  WHY: the flag is a compile-time option, so each value owns one cache entry; a per-call
  recompilation would show up as a growing cache (and break the runner's JIT-cache guard).

  EXPECTED: the cache grows by at most one entry per flag value on first use, then stays constant.
  """
  n = 16
  rng = np.random.default_rng(7)
  problem = Problem(
    name="spec_16",
    dimension=n,
    problem_type="TSP",
    edge_type="EUC_2D",
    coordinates=rng.random((n, 2)) * 1000.0,
    distances=None,
    capacity=None,
    demands=None,
  )
  context = ProblemContext(problem, xp=require_gpu(), seed=1)
  route = rng.permutation(n).astype(np.int32)
  sizes: dict[bool, list[int]] = {}
  for flag in (False, True):
    sizes[flag] = []
    for _ in range(3):
      strategy = LocalSearchGPUTourThreeOpt(max_iterations=1, mode="batch", skip_redundant_two_opt_cases=flag)
      strategy.improve(route, context)
      sizes[flag].append(_compile_kernel_cached.cache_info().currsize)
    assert len(set(sizes[flag])) == 1, f"flag={flag}: cache size moved across calls: {sizes[flag]}"
  assert sizes[True][0] - sizes[False][-1] <= 1
