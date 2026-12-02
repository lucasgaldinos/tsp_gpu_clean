# ruff: noqa: S101
"""CPU-only tests of the pure helpers of the validation scripts (the GPU and `tsp-report` runs are the scripts).

The structural audit of gate 5 must be able to fail: a synthetic kernel with a barrier reachable from the warp code and
a serial `tid == 0` loop is flagged, and the real `LocalSearchGPURouteThreeOpt` kernel is not.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import validate_checkpoint_twin_paths as twins
import validate_cohort_unpaired_flag as cohort
import validate_directed_three_opt_time_ratio as ratio
import validate_route_three_opt_gates as gates
import validation_common as common

if TYPE_CHECKING:
  from pathlib import Path

_BAD_KERNEL = """
static __device__ void leaf(int *a) { __syncthreads(); a[0] = 1; }
static __device__ void warp_route_queue(int *a, int tid)
{
    // __syncthreads() inside a comment must not count
    if (tid == 0)
    {
        for (int i = 0; i < 100; ++i) { a[i] = 0; }
    }
    leaf(a);
}
extern "C" __global__ void kernel(int *a, int n) { warp_route_queue(a, threadIdx.x); }
"""

_GOOD_KERNEL = """
static __device__ void warp_route_queue(int *a, int lane)
{
    if (lane == 0) { a[0] = atomicAdd(a + 1, 1); }
}
extern "C" __global__ void kernel(int *a, int n)
{
    if (blockIdx.x >= n) { return; }
    warp_route_queue(a, threadIdx.x & 31);
    __syncthreads();
}
"""


def test_parser_finds_functions_and_strips_comments() -> None:
  """WHAT: every column-0 device function is parsed with a comment-free body."""
  functions = {fn.name: fn for fn in gates.parse_device_functions(_BAD_KERNEL, "bad.cu")}
  assert set(functions) == {"leaf", "warp_route_queue", "kernel"}
  assert "inside a comment" not in functions["warp_route_queue"].body


def test_audit_flags_barrier_and_serial_loop() -> None:
  """WHAT: a barrier reachable from the warp root and a `tid == 0` loop are both reported (the gate can fail)."""
  functions = gates.parse_device_functions(_BAD_KERNEL, "bad.cu")
  graph = gates.call_graph(functions)
  reach = gates.reachable(graph, "warp_route_queue")
  assert reach == {"warp_route_queue", "leaf"}
  assert [fn.name for fn in functions if fn.name in reach and "__syncthreads" in fn.body] == ["leaf"]
  warp = next(fn for fn in functions if fn.name == "warp_route_queue")
  blocks = gates.guarded_blocks(warp.body, gates._TID0_PATTERN)
  assert len(blocks) == 1
  assert blocks[0][0].startswith("if (tid")
  assert gates._LOOP_PATTERN.search(blocks[0][1])


def test_audit_passes_a_clean_kernel() -> None:
  """WHAT: a lane-0 single statement and a block barrier outside the warp root raise nothing."""
  functions = gates.parse_device_functions(_GOOD_KERNEL, "good.cu")
  reach = gates.reachable(gates.call_graph(functions), "warp_route_queue")
  assert all("__syncthreads" not in fn.body for fn in functions if fn.name in reach)
  warp = next(fn for fn in functions if fn.name == "warp_route_queue")
  blocks = gates.guarded_blocks(warp.body, gates._TID0_PATTERN)
  assert len(blocks) == 1
  assert not gates._LOOP_PATTERN.search(blocks[0][1])


def test_real_route_kernel_passes_gate5() -> None:
  """WHAT: the shipped kernel has its grid guard, no barrier under `warp_route_queue`, no serial `tid == 0` loop."""
  audit = gates.audit_kernel_structure(common.ROUTE_KERNEL_DIR / gates.KERNEL_ENTRY_FILE)
  assert audit["grid_guards"][0]["guard"] is not None
  assert audit["syncthreads_reachable_from_warp_code"] == []
  assert audit["serial_guard_blocks_with_loop"] == []
  assert "route_segmented_passes" not in audit["warp_reachable_functions"]


def test_lane_utilisation_matches_the_closed_form() -> None:
  """WHAT: a two-customer route fills 1 of 32 lanes; ten customers fill `165 / (32 * 6)` of the chunk grid."""
  assert gates.lane_utilisation(2)["lanes_holding_work"] == 1
  assert math.isclose(gates.lane_utilisation(2)["lane_utilisation"], 1 / 32)
  assert math.isclose(gates.lane_utilisation(10)["lane_utilisation"], 165 / (32 * 6))


def test_instance_builders_are_seeded() -> None:
  """WHAT: the fixed instance and populations are reproducible, and populations are permutations."""
  assert np.array_equal(common.euclidean_coordinates(30, 1), common.euclidean_coordinates(30, 1))
  population = common.random_permutations(3, 20, 5)
  assert np.array_equal(population, common.random_permutations(3, 20, 5))
  assert all(sorted(row) == list(range(20)) for row in population.tolist())
  problem = ratio.make_problem(25, 7)
  assert problem.dimension == 25
  assert problem.problem_type == "TSP"


def test_twin_payload_relabels_a_copy() -> None:
  """WHAT: the `CVRP` twin changes `problem_type` (also in the metadata) and never the source payload."""
  source = {"problem_type": "TSP", "problem_metadata": {"problem_type": "TSP"}, "raw_seeds": [1, 2]}
  twin = twins.twin_payload(source, "CVRP")
  assert twin["problem_type"] == "CVRP"
  assert twin["problem_metadata"]["problem_type"] == "CVRP"
  assert source["problem_type"] == "TSP"
  assert source["problem_metadata"] == {"problem_type": "TSP"}


def test_tree_comparison_tolerates_only_the_generated_stamp(tmp_path: Path) -> None:
  """WHAT: a different `Generated:` stamp is counted apart; any other byte difference is reported as different."""
  left, right = tmp_path / "left", tmp_path / "right"
  for side, stamp, body in ((left, "2026-12-02 10:00:00", "x"), (right, "2026-12-02 10:00:09", "x")):
    (side / "tables").mkdir(parents=True)
    (side / "tables" / "benchmark.md").write_text(f"Generated: {stamp}\n{body}\n", encoding="utf-8")
    (side / "same.json").write_text("{}", encoding="utf-8")
    (side / "tables" / "other.md").write_text(f"data {body}\n", encoding="utf-8")
  (right / "tables" / "other.md").write_text("data y\n", encoding="utf-8")
  result = cohort.compare_trees(left, right)
  assert result["byte_identical"] == 1
  assert result["timestamp_only_files"] == ["tables/benchmark.md"]
  assert result["different"] == ["tables/other.md"]
