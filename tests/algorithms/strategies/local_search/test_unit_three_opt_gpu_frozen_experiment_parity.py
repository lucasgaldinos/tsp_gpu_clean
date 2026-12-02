"""Bit-identity of `LocalSearchGPUTourThreeOpt` against the frozen experiment copy (`DP18-5`).

`benchmark_scripts/experiments-and-examples/experiment-comparing-3opt-and-2opt/gpu_three_opt.py`
is the frozen oracle that reproduces the experiment's `results/` without depending on `src/`.
With `skip_redundant_two_opt_cases=False` the core class must return the same arrays, tie for
tie, so the default scan stays reproducible. The copy is loaded from its file path; a missing
file is a failure, never a skip, because the parity claim would otherwise vanish silently.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchGPUTourThreeOpt
from protocols.backend import require_gpu
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from algorithms.strategies.local_search import ThreeOptGPUMode
  from data_models.problem import Problem

_FROZEN_COPY: Path = (
  Path(__file__).resolve().parents[4]
  / "benchmark_scripts"
  / "experiments-and-examples"
  / "experiment-comparing-3opt-and-2opt"
  / "gpu_three_opt.py"
)
_POPULATION: int = 32
_SEED: int = 123


@pytest.fixture(scope="module")
def frozen_class() -> type[Any]:
  """Import `LocalSearchGPUThreeOpt` from the frozen copy by file path once, failing when it is absent."""
  assert _FROZEN_COPY.is_file(), f"frozen experiment copy is missing: {_FROZEN_COPY}"
  module_name = "_frozen_experiment_gpu_three_opt"
  spec = importlib.util.spec_from_file_location(module_name, _FROZEN_COPY)
  assert spec is not None
  assert spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules[module_name] = module
  try:
    spec.loader.exec_module(module)
  finally:
    sys.modules.pop(module_name, None)
  frozen: type[Any] = module.LocalSearchGPUThreeOpt
  return frozen


@pytest.mark.gpu
@pytest.mark.parametrize("passes", [1, 3])
@pytest.mark.parametrize("candidate_k", [None, 5])
@pytest.mark.parametrize("mode", ["batch", "multi_move", "naive"])
@pytest.mark.parametrize("fixture", ["burma14_problem", "berlin52_problem"])
def test_core_class_is_bit_identical_to_the_frozen_experiment_copy(
  request: pytest.FixtureRequest,
  frozen_class: type[Any],
  fixture: str,
  mode: ThreeOptGPUMode,
  candidate_k: int | None,
  passes: int,
) -> None:
  """WHAT: 32 random tours per configuration, core class (flag `False`) versus the frozen copy.

  WHY: the experiment's frozen `results/` were produced by the copy; any array that differs means
  the default scan no longer reproduces them. 24 configurations x 32 tours = 768 tours.

  EXPECTED: `array_equal` on the whole `(32, n)` result, including every tie-break.
  """
  cp = require_gpu()
  problem: Problem = request.getfixturevalue(fixture)
  context = ProblemContext(problem, xp=cp, seed=1)
  rng = np.random.default_rng(_SEED)
  tours = np.stack([rng.permutation(problem.dimension) for _ in range(_POPULATION)]).astype(np.int32)

  expected = np.asarray(
    frozen_class(max_iterations=passes, mode=mode, candidate_k=candidate_k).improve_batch(tours.copy(), context)
  )
  got = np.asarray(
    LocalSearchGPUTourThreeOpt(
      max_iterations=passes, mode=mode, candidate_k=candidate_k, skip_redundant_two_opt_cases=False
    ).improve_batch(tours.copy(), context)
  )

  assert expected.shape == (_POPULATION, problem.dimension)
  assert np.array_equal(got, expected), f"{int((got != expected).any(axis=1).sum())}/{_POPULATION} tours differ"
