"""Checkpoint provenance of route 3-opt hyperparameters set outside the JSON config (`BUG-17`, `BUG-18`).

`get_strategy_params` merges the configured params with a fixed list of live attributes. A
`hybrid_threshold` passed straight to the constructor (a programmatic pipeline, not `algorithms.json`)
must still reach the checkpoint, or two runs with different warp/block hand-off points look identical.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from algorithms.strategies.local_search.three_opt_route_gpu import LocalSearchGPURouteThreeOpt
from benchmarking.runner.orchestration_helpers import get_strategy_params


def test_live_hybrid_threshold_is_recorded_without_a_config_entry() -> None:
  instance = SimpleNamespace(local_search=LocalSearchGPURouteThreeOpt(hybrid_threshold=64))
  config: Any = SimpleNamespace(strategies={})

  params = get_strategy_params("local_search", instance=instance, config=config)

  assert params["hybrid_threshold"] == 64
  assert params["class"] == "LocalSearchGPURouteThreeOpt"
