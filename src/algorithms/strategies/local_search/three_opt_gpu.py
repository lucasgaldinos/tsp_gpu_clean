"""
GPU 3-opt local search for single tours (`DP18-2`).

`LocalSearchGPUTourThreeOpt` mirrors [two_opt.py::LocalSearchGPUTourTwoOpt](./two_opt.py):
one CUDA operand pipeline shared by three kernel families that all include
`kernels/three_opt_common.cuh`.

- `"batch"`: `three_opt_batch.cu`, one block per tour, one steepest 3-opt move per pass.
- `"multi_move"`: `three_opt_multi_move.cu`, greedy disjoint multi-move per pass
  (Rocki & Suda, 2013).
- `"naive"`: `three_opt_single.cu`, per-tour `CPU -> GPU -> CPU` transfers, the Chapter 4
  transfer baseline.

The CPU twin is [three_opt.py::LocalSearchCPUTourThreeOpt](./three_opt.py).

References:
    - Lin, S. (1965). "Computer Solutions of the Traveling Salesman Problem."
      Bell System Technical Journal, 44(10), 2245-2269.
    - Johnson, D. S., & McGeoch, L. A. (1997). "The Traveling Salesman Problem:
      A Case Study in Local Optimization." Local Search in Combinatorial Optimization.
    - Rocki, K., & Suda, R. (2012). "Accelerating 2-opt and 3-opt Local Search Using
      GPU in the Travelling Salesman Problem." IEEE HPCS, pp. 489-495.
    - Rocki, K., & Suda, R. (2013). "High Performance GPU Accelerated Local
      Optimization in TSP." IEEE IPDPSW, pp. 1788-1796.
    - O'Neil, M. A., & Burtscher, M. (2015). "Rethinking the Parallelization of
      Random-Restart Hill Climbing." GPGPU-8, pp. 99-108.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Literal, override

import numpy as np

from protocols.backend import require_gpu
from utils.gpu_helpers import load_kernel, prev_power_of_2
from utils.phase_timer import time_strategy
from utils.route_helpers import (
  candidate_lists_admissible,
  ensure_routes_batch,
  is_gpu_array,
  restore_routes_shape,
)

from .directed_helpers import reject_atsp, require_full_cyclic_tour
from .gpu_base import BaseLocalSearchGPU
from .three_opt import ThreeOptTopology, three_opt_topology

if TYPE_CHECKING:
  from protocols.problem_context import ProblemContext
  from protocols.types import Route, RouteOrRoutes

type ThreeOptGPUMode = Literal["batch", "multi_move", "naive"]
"""Kernel family selected by `LocalSearchGPUTourThreeOpt`, mirroring `TwoOptGPUMode`."""

_GPU_MODES: frozenset[str] = frozenset({"batch", "multi_move", "naive"})

#: Kernel source and entry point per GPU mode.
_GPU_KERNELS: dict[str, tuple[str, str]] = {
  "batch": ("three_opt_batch.cu", "three_opt_batch_kernel"),
  "multi_move": ("three_opt_multi_move.cu", "three_opt_multi_move_batch_kernel"),
  "naive": ("three_opt_single.cu", "three_opt_kernel"),
}

#: `-DTHREE_OPT_OPEN_PATH` per topology: 0 builds the unchanged cycle/depot code, 1 and 2 the
#: virtual-edge variants with a fixed and a free start (`three_opt_common.cuh`).
_OPEN_PATH_CODE: dict[ThreeOptTopology, int] = {
  "cycle": 0,
  "depot_route": 0,
  "open_fixed_start": 1,
  "open_free_start": 2,
}

#: Largest `n` whose tour and edge costs are cached in shared memory together
#: (`8 * n + 5 * 4 * 256 B + election scratch <= 38 KB < 48 KB`).
_DEFAULT_MAX_SHARED_TOUR_CITIES: int = 4_096

#: Per-thread shared integers: delta, `i`, `j`, `k`, reconnection case.
_SHMEM_INTS_PER_THREAD: int = 5


def _shared_mem_bytes(block_size: int, n: int, *, use_shared_tour: bool) -> int:
  """Return dynamic shared-memory bytes per block.

  The five per-thread candidate arrays are always reserved; the shared tour copy and its
  precomputed edge costs (`2 * n` ints) are added only when `use_shared_tour`, so larger
  tours scan global memory instead of exceeding the 48 KB per-block budget.
  """
  base = block_size * _SHMEM_INTS_PER_THREAD * 4
  return base + 2 * n * 4 if use_shared_tour else base


class LocalSearchGPUTourThreeOpt(BaseLocalSearchGPU):
  """
  GPU 3-opt local search with a selectable kernel family.

  All three families evaluate the same seven reconnections per cut triple and honour
  `candidate_k` through the context-owned `N_k` table. Grid modes perform one batched
  H2D/D2H transfer; a CuPy-resident population is refined in place in VRAM. `"naive"`
  keeps the per-tour transfer baseline.

  When several moves tie on the steepest delta, the order is `(i mod B, i)` over the first cuts
  `i`, with `B = prev_power_of_2(min(threads_per_block, max_anchors))`: anchors are strided over
  the block, each thread keeps its first minimum (strict `<`), and the election keeps the smallest
  thread. The CPU twin scans anchors by increasing `i`; the two orders coincide when the anchor
  count is at most `B`, so CPU/GPU parity is by cost and arrays may differ only on a cross-anchor
  tie. The delta itself is always the exact minimum of the pass.

  Open paths (`return_to_depot=False`) run the virtual-edge variants (`analysis-3opt.md`
  section 8.3), compiled as separate specialisations (`-DTHREE_OPT_OPEN_PATH`) so the cycle and
  depot-bounded kernels keep their code: the edge `(t[n - 1], t[0])` costs 0, and a free start
  (`fixed_start=False` in `resolve_route_topology`) adds the anchor `i = -1`. Candidate lists
  are never admissible on open paths, so `candidate_k` falls back to the exhaustive scan.

  `skip_redundant_two_opt_cases` governs every exhaustive scan that runs, including the one
  that replaces the candidate scan when `candidate_lists_admissible` is False. With `True` it
  skips the per-triple reconnection cases 2 and 3, which are 2-opt moves already reached by
  case 1 and by pure 3-opt cases at other triples; the result can then be the mirrored
  array of the same cycle (`analysis-3opt.md` section 5). With candidate lists active the
  flag has no effect, because the candidate scan never evaluates per-triple cases 2 and 3
  (`analysis-3opt.md` section 3.2). `False` keeps the full scan and its tie-breaking.

  The deltas assume `d(u, v) == d(v, u)`, so an `ATSP` context raises `ValueError` (`BUG-140`);
  [three_opt_gpu.py::LocalSearchGPUTourThreeOptAsymmetric](./three_opt_gpu.py) prices directed arcs.
  """

  #: Directed (`ATSP`) pricing: the `positions` kernel argument carries the flip prefix `G`.
  _DIRECTED: ClassVar[bool] = False
  #: Extra NVRTC options of the specialisation (`-DTHREE_OPT_DIRECTED=1` for the directed build).
  _KERNEL_OPTIONS: ClassVar[tuple[str, ...]] = ()

  def __init__(
    self,
    max_iterations: int = 10,
    mode: ThreeOptGPUMode = "batch",
    threads_per_block: int = 256,
    max_matrix_dimension: int | None = None,
    max_shared_tour_cities: int = _DEFAULT_MAX_SHARED_TOUR_CITIES,
    candidate_k: int | None = None,
    inner_candidate_k: int | None = None,
    skip_redundant_two_opt_cases: bool = False,
  ) -> None:
    """
    Initialize the GPU 3-opt strategy.

    Args:
        max_iterations: Maximum 3-opt passes per route; `0` disables refinement.
        mode: Kernel family, one of `"batch"`, `"multi_move"`, `"naive"`.
        threads_per_block: Maximum CUDA threads per block (rounded down to a power of 2).
        max_matrix_dimension: `n` above which coordinate-based problems use on-the-fly
            distances (`None` defers to the context value).
        max_shared_tour_cities: `n` above which tour and edge costs are read from global
            memory instead of shared memory.
        candidate_k: Neighbour-list width `N_k`; `None` or `<= 0` keeps the exhaustive scan.
        inner_candidate_k: Optional cap on the second endpoint's neighbours (`None` uses
            `candidate_k`).
        skip_redundant_two_opt_cases: `True` skips the per-triple cases 2 and 3 in every
            exhaustive scan; no effect while candidate lists are active (see the class docstring).
    """
    super().__init__(
      threads_per_block=threads_per_block,
      max_matrix_dimension=max_matrix_dimension,
      candidate_k=candidate_k,
    )
    if mode not in _GPU_MODES:
      raise ValueError(f"Invalid 3-opt GPU mode {mode!r}; expected one of {sorted(_GPU_MODES)}")
    if max_iterations < 0:
      raise ValueError(f"max_iterations must be >= 0, got {max_iterations}")
    if threads_per_block <= 0:
      raise ValueError(f"threads_per_block must be > 0, got {threads_per_block}")
    if max_shared_tour_cities < 0:
      raise ValueError(f"max_shared_tour_cities must be >= 0, got {max_shared_tour_cities}")
    if inner_candidate_k is not None and inner_candidate_k < 0:
      raise ValueError(f"inner_candidate_k must be >= 0 or None, got {inner_candidate_k}")
    self.mode: ThreeOptGPUMode = mode
    self.max_iterations: int = max_iterations
    self.max_shared_tour_cities: int = max_shared_tour_cities
    self.inner_candidate_k: int | None = inner_candidate_k
    self.skip_redundant_two_opt_cases: bool = skip_redundant_two_opt_cases
    self._kernels: dict[int, Any] = {}

  def _get_kernel(self, topology: ThreeOptTopology) -> Any:
    """Lazily compile and return the CUDA kernel for `mode`, `skip_redundant_two_opt_cases` and `topology`.

    The topology is a compile-time specialisation (`THREE_OPT_OPEN_PATH`): cycles and depot-bounded
    routes build the unchanged code (`0`), open paths the virtual-edge variants. One instance may
    meet several topologies, so the compiled kernels are cached per specialisation.
    """
    open_path_code = _OPEN_PATH_CODE[topology]
    kernel = self._kernels.get(open_path_code)
    if kernel is None:
      source, entry_point = _GPU_KERNELS[self.mode]
      kernel = load_kernel(
        source,
        entry_point,
        __file__,
        extra_options=(
          f"-DTHREE_OPT_SKIP_TWO_OPT_CASES={int(self.skip_redundant_two_opt_cases)}",
          f"-DTHREE_OPT_OPEN_PATH={open_path_code}",
          *self._KERNEL_OPTIONS,
        ),
      )
      self._kernels[open_path_code] = kernel
    return kernel

  def _validate_context(self, context: ProblemContext) -> None:
    """Reject `ATSP`: the symmetric deltas misprice directed arcs (`BUG-140`).

    The declared `problem_type` decides, never the matrix values.
    """
    reject_atsp(context, type(self).__name__)

  def _uses_candidates(self, context: ProblemContext, n: int) -> bool:
    """Return True when the candidate-list scan runs: `candidate_k` set and the topology admits it."""
    return self.candidate_k is not None and self.candidate_k > 0 and candidate_lists_admissible(context, n)

  def _warmup_impl(self, context: ProblemContext) -> None:
    """Compile the specialisation for the context's topology and launch it once on a valid permutation."""
    self._get_kernel(three_opt_topology(context))
    self.improve_batch(self._warmup_batch(context, rows=1), context)

  def improve(self, route: Route, context: ProblemContext) -> Route:
    """Improve a single 1D route `(n_cities,)` through the selected GPU kernel family."""
    return self.improve_batch(route, context)

  @time_strategy
  def improve_batch(self, routes: RouteOrRoutes, context: ProblemContext) -> RouteOrRoutes:
    """Improve a 1D route `(n_cities,)` or 2D batch `(N, n_cities)` on GPU.

    Raises:
        GPUUnavailableError: When CuPy or a CUDA device is missing; the strategy never
            degrades into the CPU twin, which would corrupt the CPU/GPU comparison (`DP9-2`).
    """
    require_gpu()
    self._validate_context(context)
    if self.mode == "naive":
      return self._improve_naive(routes, context)
    return self._improve_grid(routes, context)

  def _launch_geometry(self, context: ProblemContext, n: int) -> tuple[ThreeOptTopology, int, bool, int]:
    """Return `(topology, block_size, use_shared_tour, shared_mem_bytes)` for routes of width `n`."""
    cp = require_gpu()
    topology = three_opt_topology(context)
    dev_shared_mem = int(getattr(cp.cuda.Device(), "attributes", {}).get("MaxSharedMemoryPerBlock", 48 * 1024))
    max_anchors = max(1, n - 3) if topology == "depot_route" else n
    block_size = prev_power_of_2(min(self.threads_per_block, max_anchors), min_val=1, max_val=256)
    use_shared_tour = (
      n <= self.max_shared_tour_cities and _shared_mem_bytes(block_size, n, use_shared_tour=True) <= dev_shared_mem
    )
    return (
      topology,
      block_size,
      use_shared_tour,
      _shared_mem_bytes(block_size, n, use_shared_tour=use_shared_tour),
    )

  def _inner_width(self, candidate_count: int) -> int:
    """Return the inner-loop width: `inner_candidate_k` capped by the table width."""
    inner = self.inner_candidate_k
    return min(candidate_count, inner) if inner is not None and inner > 0 else candidate_count

  def _improve_naive(self, routes: RouteOrRoutes, context: ProblemContext) -> RouteOrRoutes:
    """Run the per-route `three_opt_single.cu` baseline with one transfer pair per route."""
    cp = require_gpu()
    batch, was_1d = ensure_routes_batch(routes)
    num_routes, n = batch.shape
    if n < 4 or self.max_iterations <= 0:
      return restore_routes_shape(batch.copy(), was_1d)

    input_on_gpu: bool = is_gpu_array(batch)
    batch_np = cp.asnumpy(batch) if input_on_gpu else np.asarray(batch, dtype=np.int32)

    topology, block_size, use_shared_tour, shared_mem = self._launch_geometry(context, n)
    distances_cpu = context.get_cpu_distances()
    distances_gpu = cp.asarray(distances_cpu, dtype=cp.int32)
    self.h2d_bytes += int(distances_cpu.nbytes)
    dist_stride: int = int(distances_gpu.shape[1])

    candidate_count: int = 0
    inner_count: int = 0
    d_candidates: Any = 0
    d_positions: Any = 0
    if self._uses_candidates(context, n):
      d_candidates = self._resolve_candidate_table(context, int(self.candidate_k or 0))
      candidate_count = int(d_candidates.shape[1])
      inner_count = self._inner_width(candidate_count)
      d_positions = cp.empty(n, dtype=cp.int32)
    elif self._DIRECTED:
      # Directed build: the `positions` argument carries the `G` buffer (`DP18-9`).
      d_positions = cp.empty(n, dtype=cp.int32)
    d_edge_costs: Any = 0 if use_shared_tour else cp.empty(n, dtype=cp.int32)
    kernel = self._get_kernel(topology)

    improved = np.empty_like(batch_np, dtype=np.int32)
    for idx in range(num_routes):
      tour = batch_np[idx]
      d_tour = cp.asarray(tour, dtype=cp.int32)
      self.h2d_bytes += int(tour.nbytes)
      for _ in range(self.max_iterations):
        kernel(
          (1,),
          (block_size,),
          (
            d_tour,
            distances_gpu,
            np.int32(n),
            np.int32(dist_stride),
            np.int32(1 if topology == "depot_route" else 0),
            np.int32(1 if use_shared_tour else 0),
            d_candidates,
            np.int32(candidate_count),
            np.int32(inner_count),
            d_positions,
            d_edge_costs,
          ),
          shared_mem=shared_mem,
        )
        self.kernel_launches += 1
      improved[idx] = d_tour.get()
      self.d2h_bytes += int(tour.nbytes)

    if input_on_gpu:
      return restore_routes_shape(cp.asarray(improved, dtype=cp.int32), was_1d)
    return restore_routes_shape(improved, was_1d)

  def _improve_grid(self, routes: RouteOrRoutes, context: ProblemContext) -> RouteOrRoutes:
    """Run the `N`-block grid kernels (`batch` or `multi_move`) with one batched transfer."""
    cp = require_gpu()
    batch, was_1d = ensure_routes_batch(routes)
    batch_size, n = batch.shape
    if n < 4 or self.max_iterations <= 0:
      return restore_routes_shape(batch.copy(), was_1d)

    input_on_gpu: bool = is_gpu_array(batch)
    if input_on_gpu:
      d_population = cp.ascontiguousarray(batch.copy(), dtype=cp.int32)
    else:
      batch_np = np.asarray(batch, dtype=np.int32)
      d_population = cp.asarray(batch_np, dtype=cp.int32)
      self.h2d_bytes += int(batch_np.nbytes)

    topology, block_size, use_shared_tour, shared_mem = self._launch_geometry(context, n)
    d_distances, d_coords, edge_type_code = self._resolve_distance_operands(context, int(context.dimension))
    dist_stride: int = int(context.dimension if isinstance(d_distances, int) else d_distances.shape[1])

    candidate_count: int = 0
    inner_count: int = 0
    d_candidates: Any = 0
    d_positions: Any = 0
    if self._uses_candidates(context, n):
      d_candidates = self._resolve_candidate_table(context, int(self.candidate_k or 0))
      candidate_count = int(d_candidates.shape[1])
      inner_count = self._inner_width(candidate_count)
      d_positions = cp.empty((batch_size, n), dtype=cp.int32)
    elif self._DIRECTED:
      # Directed build: the `positions` argument carries one `G` row per route (`DP18-9`).
      d_positions = cp.empty((batch_size, n), dtype=cp.int32)
    d_edge_costs: Any = 0 if use_shared_tour else cp.empty((batch_size, n), dtype=cp.int32)

    kernel = self._get_kernel(topology)
    for _ in range(self.max_iterations):
      kernel(
        (batch_size,),
        (block_size,),
        (
          d_population,
          d_distances,
          d_coords,
          np.int32(n),
          np.int32(dist_stride),
          np.int32(batch_size),
          np.int32(edge_type_code),
          np.int32(1 if topology == "depot_route" else 0),
          np.int32(1 if use_shared_tour else 0),
          d_candidates,
          np.int32(candidate_count),
          np.int32(inner_count),
          d_positions,
          d_edge_costs,
        ),
        shared_mem=shared_mem,
      )
      self.kernel_launches += 1

    # No host-device barrier (`BUG-15`): a resident result stays stream-ordered for the
    # caller, and the D2H branch synchronizes implicitly through `.get()`.
    if input_on_gpu:
      return restore_routes_shape(d_population, was_1d)
    improved = d_population.get()
    self.d2h_bytes += int(improved.nbytes)
    return restore_routes_shape(improved, was_1d)


class LocalSearchGPUTourThreeOptAsymmetric(LocalSearchGPUTourThreeOpt):
  """
  GPU 3-opt with directed deltas for `ATSP` (`DP18-9`, `BUG-140`); also accepts `TSP`.

  The same three kernel families as [three_opt_gpu.py::LocalSearchGPUTourThreeOpt](./three_opt_gpu.py),
  built from the same `.cu` sources with `-DTHREE_OPT_DIRECTED=1`: no kernel is duplicated and the
  symmetric specialisations keep their machine code. Each pass first builds the flip-cost prefix `G` of
  every route with a block-parallel scan
  ([directed_flip_prefix.cuh::directed_flip_prefix_build](./kernels/directed_flip_prefix.cuh)); the
  `positions` kernel argument carries it, so the kernel ABI does not change. A scan then prices each
  case on its travelled arcs (case 5 reads `e->b`, case 6 `e->c`, case 7 `d->b`) and adds the flip cost of
  every segment the reconnection leaves reversed: S1 for cases 1, 4, 6; S2 for 2, 4, 7; the block
  `(i + 1, k)` for case 3; nothing for case 5 (`G_y - G_x` per flip). On a symmetric matrix `G` is zero and
  the tours equal those of the symmetric class.

  Scope:

  - Only full cyclic tours are accepted; an open path or a depot-bounded route raises
    `ValueError`.
  - Case 3 at `(i, k) = (0, n - 1)` is scanned: it reads the same cycle backwards, an identity only on a
    symmetric matrix, so the exclusion is a compile-time switch of the symmetric build alone.
  - `candidate_k` is accepted but ignored: the scan is always exhaustive, as for an open path. Directed
    pruning would need an outgoing and an incoming candidate list per node, a separate measured task, and
    `candidate_lists_admissible` is shared with the mutations.
  - `G` is `int32` like every kernel delta, and `|G_x| <= cost(tour) + cost(reversed tour)` because each
    prefix term is a difference of two arc costs: both directed tour costs must stay below `2^30` or the
    prefix and the deltas can overflow.
  """

  _DIRECTED: ClassVar[bool] = True
  _KERNEL_OPTIONS: ClassVar[tuple[str, ...]] = ("-DTHREE_OPT_DIRECTED=1",)

  @override
  def _validate_context(self, context: ProblemContext) -> None:
    """Accept `TSP` and `ATSP` full cyclic tours only."""
    require_full_cyclic_tour(context, type(self).__name__)

  @override
  def _uses_candidates(self, context: ProblemContext, n: int) -> bool:
    """Always the exhaustive scan: directed candidate lists are not implemented."""
    return False


__all__: list[str] = [
  "LocalSearchGPUTourThreeOpt",
  "LocalSearchGPUTourThreeOptAsymmetric",
  "ThreeOptGPUMode",
]
