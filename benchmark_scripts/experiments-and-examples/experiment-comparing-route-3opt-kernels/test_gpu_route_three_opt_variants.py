# ruff: noqa: S101
"""Parity, constructor, config and self-containment tests of the intra-route 3-opt variants `S`, `C` and `C-hybrid`.

Every variant must return the rows of `LocalSearchCPURouteThreeOpt` (same moves, same tie order) for closed and open
routes with and without `max_route_distance`, the three `hybrid_threshold` entries of `configs/algorithms.json`
must instantiate through `load_algorithms_config`, and the frozen kernels must include only headers of this folder.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchCPURouteThreeOpt
from benchmarking.runner.config_loader import load_algorithms_config
from benchmarking.runner.config_validation import _validate_algorithms, _validate_ga_params
from data_models.problem import Problem
from data_models.vrp_constraints import VRPConstraints
from protocols.algorithm_strategies import LocalSearchStrategy
from protocols.backend import cupy_backend
from protocols.problem_context import ProblemContext

EXP_DIR: Path = Path(__file__).resolve().parent
CONFIG_DIR: Path = EXP_DIR / "configs"
KERNELS_DIR: Path = EXP_DIR / "kernels"


def _load_variants() -> Any:
  """Import `gpu_route_three_opt_variants.py` directly from this experiment directory."""
  module_name = "_exp_gpu_route_three_opt_variants_under_test"
  if module_name in sys.modules:
    return sys.modules[module_name]
  spec = importlib.util.spec_from_file_location(module_name, EXP_DIR / "gpu_route_three_opt_variants.py")
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  sys.modules[module_name] = mod
  spec.loader.exec_module(mod)
  return mod


variants = _load_variants()


def _cupy() -> Any:
  """Return the CuPy module or skip the test."""
  cp = cupy_backend()
  if cp is None:
    pytest.skip("CuPy is not importable")
  return cp


def _instance(*, closed: bool, limit: float | None) -> tuple[Problem, np.ndarray]:
  """60 customers, routes of random length (one long, several short) and the matching `0`-delimited rows."""
  rng = np.random.default_rng(13)
  dim = 61
  coords = rng.uniform(0.0, 100.0, size=(dim, 2))
  coords[0] = [50.0, 50.0]
  problem = Problem(
    name="route_variants",
    dimension=dim,
    problem_type="CVRP" if closed else "OVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=dim,
    demands=np.concatenate(([0], np.ones(dim - 1, dtype=np.int64))),
    constraints=VRPConstraints(capacity=dim, max_route_distance=limit, return_to_depot=closed),
  )
  lengths = [34, 3, 2, 9, 5, 7]
  batch = np.zeros((5, sum(lengths) + len(lengths) + 1), dtype=np.int32)
  for row in batch:
    customers = rng.permutation(np.arange(1, dim)).astype(np.int32)
    pos, taken = 1, 0
    for length in lengths:
      row[pos : pos + length] = customers[taken : taken + length]
      pos += length + 1
      taken += length
  return problem, batch


def _build(name: str, **kwargs: Any) -> Any:
  """Instantiate a variant class by short name."""
  if name == "S":
    return variants.LocalSearchGPURouteThreeOptSegmentedBlock(**kwargs)
  if name == "C":
    return variants.LocalSearchGPURouteThreeOptWarpPerRoute(**kwargs)
  return variants.LocalSearchGPURouteThreeOptWarpBlockHybrid(hybrid_threshold=int(name.rsplit("-", 1)[1]), **kwargs)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["S", "C", "C-hybrid-8", "C-hybrid-32"])
@pytest.mark.parametrize(("closed", "limit"), [(True, None), (False, None), (True, 150.0)])
def test_variant_rows_equal_the_cpu_rows(name: str, closed: bool, limit: float | None) -> None:
  """WHAT: each variant returns the CPU rows after 10 passes (closed, open and `max_route_distance`-gated routes).

  WHY: the variants may only change who computes a pass, never which move wins or whether it is accepted; the
  hybrid threshold 8 puts the 34-, 9- and 7-customer routes on the other side of the warp/block split than 32 does.
  EXPECTED: `array_equal` against `LocalSearchCPURouteThreeOpt`.
  """
  cp = _cupy()
  problem, batch = _instance(closed=closed, limit=limit)
  cpu = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=10).improve_batch(batch, ProblemContext(problem, xp=np, seed=1))
  )
  gpu = np.asarray(
    _build(name, max_iterations=10, threads_per_block=64).improve_batch(batch, ProblemContext(problem, xp=cp, seed=1))
  )
  np.testing.assert_array_equal(gpu, cpu)
  assert not np.array_equal(cpu, batch), "the instance must give the scan something to improve"


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["S", "C"])
def test_variants_accept_instances_beyond_the_old_32_bit_rank_field(name: str) -> None:
  """WHAT: `S` and `C` refine a 1600-customer instance (routes of 10) and return the CPU rows.

  WHY: the election key of `S` packed `8 * rank + case` in 32 bits and the host rejected every instance with
  `n_cust > 1476`, although the rank depends on the route length (10 here), not on the instance size.
  EXPECTED: no `ValueError` and `array_equal` against `LocalSearchCPURouteThreeOpt`.
  """
  cp = _cupy()
  n_cust, routes = 1600, 160
  rng = np.random.default_rng(21)
  dim = n_cust + 1
  coords = rng.uniform(0.0, 100.0, size=(dim, 2))
  coords[0] = [50.0, 50.0]
  problem = Problem(
    name="beyond_rank_field",
    dimension=dim,
    problem_type="CVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=dim,
    demands=np.concatenate(([0], np.ones(dim - 1, dtype=np.int64))),
    constraints=VRPConstraints(capacity=dim, max_route_distance=None, return_to_depot=True),
  )
  batch = np.zeros((2, n_cust + routes + 1), dtype=np.int32)
  for row in batch:
    customers = rng.permutation(np.arange(1, dim)).astype(np.int32)
    for r in range(routes):
      row[1 + r * 11 : 1 + r * 11 + 10] = customers[r * 10 : (r + 1) * 10]
  cpu = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=10).improve_batch(batch, ProblemContext(problem, xp=np, seed=1))
  )
  gpu = np.asarray(
    _build(name, max_iterations=10, threads_per_block=64).improve_batch(batch, ProblemContext(problem, xp=cp, seed=1))
  )
  np.testing.assert_array_equal(gpu, cpu)
  assert not np.array_equal(cpu, batch), "the instance must give the scan something to improve"


def test_hybrid_threshold_is_required_and_validated() -> None:
  """WHAT: `hybrid_threshold` has no default and rejects non-positive and boolean values.

  WHY: the warp/block split point is the experiment's variable; a silent default would hide it in the results.
  """
  with pytest.raises(TypeError, match="hybrid_threshold"):
    variants.LocalSearchGPURouteThreeOptWarpBlockHybrid()
  with pytest.raises(ValueError, match="hybrid_threshold"):
    variants.LocalSearchGPURouteThreeOptWarpBlockHybrid(hybrid_threshold=0)
  with pytest.raises(ValueError, match="hybrid_threshold"):
    variants.LocalSearchGPURouteThreeOptWarpBlockHybrid(hybrid_threshold=True)


def test_variants_offer_no_candidate_scan() -> None:
  """WHAT: the variants are exhaustive-scan only, so `candidate_k` is not a constructor argument."""
  with pytest.raises(TypeError, match="candidate_k"):
    variants.LocalSearchGPURouteThreeOptWarpPerRoute(candidate_k=5)


def test_config_registers_three_hybrid_thresholds_and_the_s_and_c_variants() -> None:
  """WHAT: `algorithms.json` instantiates S, C and C-hybrid with the thresholds 32, 64 and 128 through the loader."""
  ga_params, algorithms = load_algorithms_config(CONFIG_DIR)
  assert _validate_ga_params(ga_params) == []
  assert _validate_algorithms(algorithms) == []

  expected = {
    "RouteThreeOpt_SegmentedBlock_GPU": variants.LocalSearchGPURouteThreeOptSegmentedBlock,
    "RouteThreeOpt_WarpPerRoute_GPU": variants.LocalSearchGPURouteThreeOptWarpPerRoute,
  }
  for name, cls in expected.items():
    local_search = algorithms[name].instantiate(ga_params).local_search
    assert type(local_search).__name__ == cls.__name__
    assert isinstance(local_search, LocalSearchStrategy)
  thresholds = []
  for threshold in (32, 64, 128):
    local_search = algorithms[f"RouteThreeOpt_WarpBlockHybrid{threshold}_GPU"].instantiate(ga_params).local_search
    assert type(local_search).__name__ == "LocalSearchGPURouteThreeOptWarpBlockHybrid"
    thresholds.append(local_search.hybrid_threshold)
  assert thresholds == [32, 64, 128]


def test_kernels_are_self_contained() -> None:
  """WHAT: every `#include` of this folder's kernels resolves to a file of `kernels/`, and the include path is only it.

  WHY: the experiment is a frozen copy; a header that resolved to `src/` would let a later `src/` edit change the
  measured kernel without the experiment's digest noticing.
  EXPECTED: no unresolved include, and `EXPERIMENT_KERNELS_DIR` is the only `-I` directory of the compile options.
  """
  include_pattern = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
  sources = [*KERNELS_DIR.glob("*.cu"), *KERNELS_DIR.glob("*.cuh")]
  assert len(sources) >= 11
  for source in sources:
    for included in include_pattern.findall(source.read_text(encoding="utf-8")):
      assert (KERNELS_DIR / included).is_file(), f"{source.name} includes {included!r}, not frozen in kernels/"
  assert variants.EXPERIMENT_KERNELS_DIR == KERNELS_DIR
  assert not hasattr(variants, "SRC_KERNELS_DIR")
