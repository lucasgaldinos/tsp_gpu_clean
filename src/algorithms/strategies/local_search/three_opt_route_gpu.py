"""GPU VRAM-resident intra-route 3-opt for `0`-delimited VRP rows (`LocalSearchGPURouteThreeOpt`, `DP18-3`).

CUDA twin of [three_opt_route_cpu.py::LocalSearchCPURouteThreeOpt](./three_opt_route_cpu.py). One block
refines one individual and one warp refines one route end to end: the route's cut triples are split in equal
contiguous chunks over the 32 lanes, the steepest move is elected by a `__shfl_xor_sync` butterfly on the
`(delta, lexicographic rank, case)` tuple and applied with `__syncwarp`, and a warp that converged takes the next route
from a block-level queue ([intra_route_three_opt.cuh](./kernels/intra_route_three_opt.cuh) over `three_opt_common.cuh`).
Nothing packs the delta and the rank into one word, so neither the instance size nor the route length is rejected. A
route's customer set, load and the `0` delimiter positions never change, and `max_route_distance` / `omega_L` gate each
move with the arithmetic of the CPU class and of the intra-route 2-opt.

Two specialisations of `three_opt_route_steepest.cu` are compiled and cached per instance: `-DTHREE_OPT_OPEN_PATH=0`
for closed routes (`CVRP`, `DCVRP`) and `-DTHREE_OPT_OPEN_PATH=1` for open routes (`OVRP`, a fixed-start path with a
virtual closing edge of cost 0), chosen from `constraints.return_to_depot`. `hybrid_threshold` and `candidate_k` are
fixed per instance and select `-DTHREE_OPT_ROUTE_BLOCK_PHASE` / `-DTHREE_OPT_ROUTE_CANDIDATES`, so a specialisation
never carries code it cannot reach.

A CuPy-resident batch is refined in place with no host transfer; the context-owned distance and candidate
operands are uploaded once. Giant-Tour `(N, n - 1)` inputs are split by the configured `RouteDecoder` and
returned as Giant-Tours, like [two_opt_star_gpu.py::LocalSearchGPURouteTwoOptStar](./two_opt_star_gpu.py).

Tie order: among equal deltas both classes pick the move a sequential scan in `(i, j, k, case)` order meets first
(case 1, the 2-opt of the cuts `(i, j)`, before cases `2..7` of the triple `(i, j, j + 1)`), so exhaustive-scan
rows agree as arrays. With `candidate_k` the anchors stay strided over the block and the tie order is that of the
candidate scan; the candidate path is never blocked by a size guard either.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from algorithms.strategies.decoding import strip_depot_delimiters
from protocols.backend import require_gpu
from utils.gpu_helpers import load_kernel, prev_power_of_2
from utils.phase_timer import time_strategy
from utils.route_helpers import ensure_routes_batch, is_gpu_array, restore_routes_shape

from .gpu_base import BaseLocalSearchGPU, ensure_gpu_workspace
from .two_opt_star_helpers import VRPSplitMode, resolve_inter_route_policies

if TYPE_CHECKING:
  from protocols.problem_context import ProblemContext
  from protocols.types import RouteOrRoutes
  from protocols.vrp_strategies import PenaltyPolicy, RouteDecoder

_KERNEL_SOURCE: str = "three_opt_route_steepest.cu"
_KERNEL_ENTRY: str = "three_opt_route_steepest_kernel"

#: Per-thread shared integers: delta, `i`, `j`, `k`, case (`three_opt_slots`) and the row-slice run counter.
_SHMEM_INTS_PER_THREAD: int = 6

#: `warp_max_customers` launch value meaning "every route is a warp route" (`INT_MAX`; the block phase is compiled out).
_WARP_UNLIMITED: int = 0x7FFFFFFF


def route_workspace_sizes(width: int, dimension: int, *, use_pos: bool) -> tuple[int, int]:
  """Per-individual workspace sizes `(int32, uint64)` of `intra_route_three_opt.cuh::route_table_make`."""
  run_cap = (width + 1) // 2
  tour_cap = width + 2 * run_cap + 2
  int_entries = 3 * run_cap + 2 * tour_cap + (dimension if use_pos else 0)
  # `best`, `rank` and `cur` hold one word per route, `pre` the exclusive prefix of the triple counts (`runs + 1`).
  return int_entries, 4 * run_cap + 1


@dataclass(frozen=True)
class LaunchShape:
  """Per-call launch geometry of the intra-route kernel: topology, block size, workspace strides, penalty weight."""

  context: ProblemContext
  closed: bool
  edge_type_code: int
  cand_k: int
  block_size: int
  int_stride: int
  key_stride: int
  omega_l: float


class LocalSearchGPURouteThreeOpt(BaseLocalSearchGPU):
  """VRAM-resident GPU intra-route 3-opt (steepest move per route and pass) for `CVRP`, `OVRP` and `DCVRP` rows."""

  def __init__(
    self,
    max_iterations: int = 10,
    candidate_k: int | None = None,
    split_mode: VRPSplitMode = "prins",
    max_matrix_dimension: int | None = None,
    threads_per_block: int = 128,
    penalty_policy: PenaltyPolicy | None = None,
    decoder: RouteDecoder | None = None,
    hybrid_threshold: int | None = None,
  ) -> None:
    """
    Initialize the GPU intra-route 3-opt strategy.

    Args:
        max_iterations: Maximum 3-opt passes per route (one steepest move each); `0` disables refinement.
        candidate_k: Neighbour-list width `N_k`; `None` keeps the exhaustive scan, an integer must be `> 0`.
        split_mode: Split decoder for Giant-Tour inputs, `"prins"` or `"greedy"`.
        max_matrix_dimension: `n` above which coordinate-based problems use on-the-fly distances.
        threads_per_block: Maximum CUDA threads per block (rounded down to a power of 2, between 32 and 256: the block
            scans the prefix of the route triple counts with full-warp shuffles).
        penalty_policy: Source of `omega_L` for `max_route_distance`; defaults to `InstanceScaledPenaltyPolicy`.
        decoder: Custom `RouteDecoder` for Giant-Tour inputs.
        hybrid_threshold: `None` refines every route with one warp. An integer `> 0` hands the routes with more
            customers than it to the whole block, which splits their triple spaces over all its threads; the routes
            up to it stay on warps. The split changes who computes a pass, never which move wins. The value is
            workload-dependent and has no default: a route's scan is `O(m^3)`, so one warp serialises a long route that
            a block could split, while a block-wide stage costs barriers and a second scan per pass on short routes.
            Measured on a GTX 1050 (compute capability 6.1, 5 SMs) in
            `benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/measure_route_three_opt_variants.py`;
            another GPU may place the break-even elsewhere.

    Raises:
        ValueError: `threads_per_block` is not `> 0`, or `hybrid_threshold` is a bool, a non-integer, `<= 0`, or does
            not fit a signed 32-bit launch argument.
    """
    if isinstance(threads_per_block, bool) or threads_per_block <= 0:
      raise ValueError(f"threads_per_block must be > 0, got {threads_per_block!r}")
    if hybrid_threshold is not None and (
      isinstance(hybrid_threshold, bool)
      or not isinstance(hybrid_threshold, int)
      or not 0 < hybrid_threshold < _WARP_UNLIMITED
    ):
      raise ValueError(
        f"hybrid_threshold must be None or an integer in [1, {_WARP_UNLIMITED - 1}], got {hybrid_threshold!r}"
      )
    super().__init__(
      threads_per_block=threads_per_block,
      max_matrix_dimension=max_matrix_dimension,
      candidate_k=candidate_k,
    )
    self.max_iterations: int = max_iterations
    self.split_mode: VRPSplitMode = split_mode
    self.hybrid_threshold: int | None = hybrid_threshold
    self.penalty_policy, self._decoder = resolve_inter_route_policies(
      split_mode=split_mode,
      max_iterations=max_iterations,
      candidate_k=candidate_k,
      max_matrix_dimension=max_matrix_dimension,
      penalty_policy=penalty_policy,
      decoder=decoder,
      use_gpu=True,
    )
    self._kernels: dict[tuple[int, bool], Any] = {}
    self._ws_int: Any = None
    self._ws_key: Any = None

  def reset_metrics(self) -> None:
    """Reset transfer/launch counters, the route workspace, decoder and penalty policy."""
    super().reset_metrics()
    self._ws_int = None
    self._ws_key = None
    for obj in (self._decoder, self.penalty_policy):
      hook = getattr(obj, "reset_metrics", None)
      if callable(hook):
        hook()

  def _get_kernel(self, *, closed: bool, matrix: bool) -> Any:
    """Lazily compile and return the specialisation for closed (`0`) or open (`1`) routes and the distance source.

    The matrix specialisation (`-DTHREE_OPT_MATRIX_ONLY=1`) drops the coordinate metric code from the nine edge lookups
    of every cut triple; coordinate-mode launches (`max_matrix_dimension`) keep the runtime branch. The block phase and
    the candidate scan are compiled in only when `hybrid_threshold` / `candidate_k` ask for them, so a pure warp kernel
    keeps the register budget of the warp code alone.
    """
    open_path_code = 0 if closed else 1
    key = (open_path_code, matrix)
    kernel = self._kernels.get(key)
    if kernel is None:
      kernel = load_kernel(
        _KERNEL_SOURCE,
        _KERNEL_ENTRY,
        __file__,
        extra_options=(
          f"-DTHREE_OPT_OPEN_PATH={open_path_code}",
          f"-DTHREE_OPT_MATRIX_ONLY={1 if matrix else 0}",
          f"-DTHREE_OPT_ROUTE_BLOCK_PHASE={0 if self.hybrid_threshold is None else 1}",
          f"-DTHREE_OPT_ROUTE_CANDIDATES={0 if self.candidate_k is None else 1}",
        ),
      )
      self._kernels[key] = kernel
    return kernel

  def _warmup_impl(self, context: ProblemContext) -> None:
    """Compile the specialisation for the context and launch it once on a minimal valid route (`BUG-25`).

    The probe holds one route of two customers, the smallest the kernel refines: the scan of a route is `O(m^3)`, so a
    probe holding every customer would make `warmup` cost `O(n^3)` (731 ms at `n = 300`) for no extra coverage.
    """
    cp = require_gpu()
    dec_warmup = getattr(self._decoder, "warmup", None)
    if callable(dec_warmup):
      dec_warmup(context)
    if context.dimension <= 2:
      return
    probe = cp.zeros((1, context.dimension + 1), dtype=cp.int32)
    probe[0, 1:3] = cp.arange(1, 3, dtype=cp.int32)
    self.improve_batch(probe, context)

  def _launch(self, d_delimited: Any, operands: tuple[Any, Any, Any], shape: LaunchShape) -> None:
    """Launch the kernel on the delimited batch; subclasses with another entry point override this and `_get_kernel`."""
    d_distances, d_coords, d_candidates = operands
    constraints = shape.context.constraints
    kernel = self._get_kernel(closed=shape.closed, matrix=not isinstance(d_distances, int))
    kernel(
      (int(d_delimited.shape[0]),),
      (shape.block_size,),
      (
        d_delimited,
        d_distances,
        d_coords,
        d_candidates,
        np.int32(d_delimited.shape[1]),
        np.int32(shape.context.dimension),
        np.int32(d_delimited.shape[0]),
        np.int32(shape.edge_type_code),
        np.int32(shape.cand_k),
        np.int32(self.max_iterations),
        np.int32(1 if constraints.max_route_distance is not None else 0),
        np.float64(constraints.max_route_distance if constraints.max_route_distance is not None else 0.0),
        np.float64(shape.omega_l if math.isfinite(shape.omega_l) else math.inf),
        np.int32(_WARP_UNLIMITED if self.hybrid_threshold is None else self.hybrid_threshold),
        self._ws_int,
        self._ws_key,
        np.int64(shape.int_stride),
        np.int64(shape.key_stride),
      ),
      shared_mem=shape.block_size * _SHMEM_INTS_PER_THREAD * 4,
    )

  @time_strategy
  def improve_batch(self, routes: RouteOrRoutes, context: ProblemContext) -> RouteOrRoutes:
    """Improve a 1D route or 2D batch on GPU with zero D2H traffic for CuPy inputs.

    Raises:
        GPUUnavailableError: When CuPy or a CUDA device is missing; the strategy never degrades into its
            CPU twin, which would corrupt the CPU/GPU comparison (`DP9-2`).
    """
    cp = require_gpu()
    batch, was_1d = ensure_routes_batch(routes)
    batch_size, width = batch.shape
    if context.dimension <= 2 or self.max_iterations <= 0 or batch_size == 0:
      return restore_routes_shape(batch.copy(), was_1d)

    input_on_gpu = is_gpu_array(batch)
    n_cust = context.dimension - 1
    is_giant_tour = width == n_cust

    if is_giant_tour:
      before_h2d = int(getattr(self._decoder, "h2d_bytes", 0))
      before_d2h = int(getattr(self._decoder, "d2h_bytes", 0))
      before_launches = int(getattr(self._decoder, "kernel_launches", 0))
      d_delimited = self._decoder.decode_batch(batch, context, return_gpu=True).routes
      self.h2d_bytes += max(0, int(getattr(self._decoder, "h2d_bytes", 0)) - before_h2d)
      self.d2h_bytes += max(0, int(getattr(self._decoder, "d2h_bytes", 0)) - before_d2h)
      self.kernel_launches += max(0, int(getattr(self._decoder, "kernel_launches", 0)) - before_launches)
    elif input_on_gpu:
      d_delimited = cp.ascontiguousarray(batch.copy(), dtype=cp.int32)
    else:
      batch_np = np.ascontiguousarray(batch, dtype=np.int32)
      d_delimited = cp.asarray(batch_np, dtype=cp.int32)
      self.h2d_bytes += int(batch_np.nbytes)

    d_distances, d_coords, edge_type_code = self._resolve_distance_operands(context, context.dimension)
    cand_k = 0
    d_candidates: Any = 0
    if self.candidate_k is not None:
      d_candidates = self._resolve_candidate_table(context, self.candidate_k)
      cand_k = int(d_candidates.shape[1])

    constraints = context.constraints
    closed = bool(constraints.return_to_depot)
    delim_width = int(d_delimited.shape[1])
    block_size = prev_power_of_2(min(self.threads_per_block, max(1, n_cust)), min_val=32, max_val=256)
    use_pos = closed and cand_k > 0
    int_stride, key_stride = route_workspace_sizes(delim_width, context.dimension, use_pos=use_pos)
    self._ws_int = ensure_gpu_workspace(self._ws_int, (batch_size * int_stride,), cp.int32)
    self._ws_key = ensure_gpu_workspace(self._ws_key, (batch_size * key_stride,), cp.uint64)
    _, omega_l, _ = self.penalty_policy.weights(context)

    self._launch(
      d_delimited,
      (d_distances, d_coords, d_candidates),
      LaunchShape(
        context=context,
        closed=closed,
        edge_type_code=edge_type_code,
        cand_k=cand_k,
        block_size=block_size,
        int_stride=int_stride,
        key_stride=key_stride,
        omega_l=omega_l,
      ),
    )
    self.kernel_launches += 1

    if is_giant_tour:
      d_out = strip_depot_delimiters(d_delimited, n_cust)
      self.kernel_launches += 1
    else:
      d_out = d_delimited

    if input_on_gpu:
      return restore_routes_shape(d_out, was_1d)
    out_host = d_out.get()
    self.d2h_bytes += int(out_host.nbytes)
    return restore_routes_shape(out_host, was_1d)


__all__: list[str] = ["LocalSearchGPURouteThreeOpt"]
