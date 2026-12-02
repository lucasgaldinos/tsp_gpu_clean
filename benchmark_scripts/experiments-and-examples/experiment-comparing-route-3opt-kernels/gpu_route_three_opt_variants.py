"""Experiment-local intra-route 3-opt kernel variants `S`, `C` and `C-hybrid` (`Task 18.6`, `DP18-3`).

All three keep the semantics of `LocalSearchGPURouteThreeOpt`: per pass every route applies its steepest improving
move, gated by the `max_route_distance` / `omega_L` arithmetic of `intra_route_three_opt.cuh`, for closed (`CVRP`,
`DCVRP`) and open (`OVRP`) routes; the scan is exhaustive (`candidate_k` is not offered) and ties resolve in the
canonical `(i, j, k, case)` order, so every variant returns the same rows as the `src/` class. They differ in who
owns a route:

- `LocalSearchGPURouteThreeOptSegmentedBlock` (`S`, `kernels/three_opt_route_segmented_block.cu`): one block per
  individual; the triple spaces of all its routes are concatenated and split in equal contiguous chunks over the block
  threads, with a two-stage per-route `atomicMin` (steepest delta, then the smallest 64-bit rank among the moves of that
  delta), so no instance size or route length is rejected.
- `LocalSearchGPURouteThreeOptWarpPerRoute` (`C`, `kernels/three_opt_route_warp_per_route.cu`): one warp per route taken
  from a block-level queue, `__shfl_xor_sync` election, `__syncwarp` reversal, no `__syncthreads` in per-warp code.
- `LocalSearchGPURouteThreeOptWarpBlockHybrid` (`C-hybrid`, `kernels/three_opt_route_warp_block_hybrid.cu`): `C` for
  routes of up to `hybrid_threshold` customers, the whole block for the larger ones. `hybrid_threshold` is required
  (no default); `configs/algorithms.json` registers 32, 64 and 128.

`C` and `C-hybrid` are the kernels `LocalSearchGPURouteThreeOpt` ships (`hybrid_threshold=None` and `=<n>`) without its
candidate path, and `S` is the block phase of the same header applied to every route; the three entry points only choose
`warp_max_customers`. The classes subclass `LocalSearchGPURouteThreeOpt`, so decoding of Giant-Tour inputs, distance
operands, penalties and the workspace are the `src/` ones (Python only); the kernel source and every header it includes
are this folder's frozen copy (`kernels/*.cuh`, taken from `src/` on 2026-12-02), and the include path is this folder
alone, so a later edit of the `src/` headers cannot change what this experiment measures.

Time them with [measure_route_three_opt_variants.py](./measure_route_three_opt_variants.py).
"""

from __future__ import annotations

import functools
import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from algorithms.strategies.local_search import three_opt_route_gpu
from algorithms.strategies.local_search.three_opt_route_gpu import LaunchShape, LocalSearchGPURouteThreeOpt
from protocols.backend import require_gpu

if TYPE_CHECKING:
  from algorithms.strategies.local_search.two_opt_star_helpers import VRPSplitMode
  from protocols.vrp_strategies import PenaltyPolicy, RouteDecoder

#: This folder's kernels: the three variant entry points and the frozen headers they include (the only include path).
EXPERIMENT_KERNELS_DIR: Path = Path(__file__).resolve().parent / "kernels"


def _dependency_digest(kernel_path: Path) -> str:
  """Digest of the kernel and every frozen header (CuPy's disk cache never sees `#include`d files)."""
  combined = hashlib.sha256(kernel_path.read_bytes())
  for header in sorted(EXPERIMENT_KERNELS_DIR.glob("*.cuh")):
    combined.update(header.name.encode())
    combined.update(header.read_bytes())
  return combined.hexdigest()


@functools.lru_cache(maxsize=16)
def _compile_variant(kernel_filename: str, entry_point: str, open_path_code: int, matrix: bool) -> Any:
  """Compile one specialisation of a variant kernel (`-DTHREE_OPT_OPEN_PATH`, `-DTHREE_OPT_MATRIX_ONLY`)."""
  cp = require_gpu()
  kernel_path = EXPERIMENT_KERNELS_DIR / kernel_filename
  digest = _dependency_digest(kernel_path)
  source = kernel_path.read_text(encoding="utf-8") + f"\n// kernel-dependency-digest: {digest}\n"
  options = (
    f"-I{EXPERIMENT_KERNELS_DIR}",
    f"-DTHREE_OPT_OPEN_PATH={open_path_code}",
    f"-DTHREE_OPT_MATRIX_ONLY={1 if matrix else 0}",
  )
  return cp.RawKernel(source, entry_point, options=options)


class _RouteVariantBase(LocalSearchGPURouteThreeOpt):
  """Common constructor and launch of the variant kernels (exhaustive scan, no candidate table)."""

  #: Kernel source under `kernels/` and its `extern "C"` entry point, set by each variant.
  kernel_filename: str = ""
  entry_point: str = ""

  def __init__(
    self,
    max_iterations: int = 10,
    split_mode: VRPSplitMode = "prins",
    max_matrix_dimension: int | None = None,
    threads_per_block: int = 128,
    penalty_policy: PenaltyPolicy | None = None,
    decoder: RouteDecoder | None = None,
  ) -> None:
    """Initialize the variant; the arguments are those of `LocalSearchGPURouteThreeOpt` minus `candidate_k`."""
    super().__init__(
      max_iterations=max_iterations,
      candidate_k=None,
      split_mode=split_mode,
      max_matrix_dimension=max_matrix_dimension,
      threads_per_block=threads_per_block,
      penalty_policy=penalty_policy,
      decoder=decoder,
    )

  def _get_kernel(self, *, closed: bool, matrix: bool) -> Any:
    """Compile (once per process) the variant specialisation for the route topology and distance source."""
    open_path_code = 0 if closed else 1
    key = (open_path_code, matrix)
    kernel = self._kernels.get(key)
    if kernel is None:
      kernel = _compile_variant(self.kernel_filename, self.entry_point, open_path_code, matrix)
      self._kernels[key] = kernel
    return kernel

  def _extra_kernel_args(self) -> tuple[Any, ...]:
    """Trailing launch arguments of the variant (none for `S` and `C`)."""
    return ()

  def _launch(self, d_delimited: Any, operands: tuple[Any, Any, Any], shape: LaunchShape) -> None:
    """Launch the variant: the `src/` argument list without the candidate table, plus `_extra_kernel_args`."""
    d_distances, d_coords, _ = operands
    constraints = shape.context.constraints
    omega_l = shape.omega_l
    kernel = self._get_kernel(closed=shape.closed, matrix=not isinstance(d_distances, int))
    kernel(
      (int(d_delimited.shape[0]),),
      (shape.block_size,),
      (
        d_delimited,
        d_distances,
        d_coords,
        np.int32(d_delimited.shape[1]),
        np.int32(shape.context.dimension),
        np.int32(d_delimited.shape[0]),
        np.int32(shape.edge_type_code),
        np.int32(self.max_iterations),
        np.int32(1 if constraints.max_route_distance is not None else 0),
        np.float64(constraints.max_route_distance if constraints.max_route_distance is not None else 0.0),
        np.float64(omega_l if math.isfinite(omega_l) else math.inf),
        self._ws_int,
        self._ws_key,
        np.int64(shape.int_stride),
        np.int64(shape.key_stride),
        *self._extra_kernel_args(),
      ),
      shared_mem=shape.block_size * three_opt_route_gpu._SHMEM_INTS_PER_THREAD * 4,
    )


class LocalSearchGPURouteThreeOptSegmentedBlock(_RouteVariantBase):
  """Variant `S`: one block per individual, triple spaces of all its routes split over the block threads."""

  kernel_filename = "three_opt_route_segmented_block.cu"
  entry_point = "three_opt_route_segmented_block_kernel"


class LocalSearchGPURouteThreeOptWarpPerRoute(_RouteVariantBase):
  """Variant `C`: one warp per route from a block-level queue, `__shfl_xor_sync` election, `__syncwarp` reversal."""

  kernel_filename = "three_opt_route_warp_per_route.cu"
  entry_point = "three_opt_route_warp_per_route_kernel"


class LocalSearchGPURouteThreeOptWarpBlockHybrid(_RouteVariantBase):
  """Variant `C-hybrid`: `C` up to `hybrid_threshold` customers per route, the whole block above it."""

  kernel_filename = "three_opt_route_warp_block_hybrid.cu"
  entry_point = "three_opt_route_warp_block_hybrid_kernel"

  def __init__(
    self,
    hybrid_threshold: int,
    max_iterations: int = 10,
    split_mode: VRPSplitMode = "prins",
    max_matrix_dimension: int | None = None,
    threads_per_block: int = 128,
    penalty_policy: PenaltyPolicy | None = None,
    decoder: RouteDecoder | None = None,
  ) -> None:
    """Initialize the hybrid; `hybrid_threshold` (customers per route, `>= 1`) has no default by design."""
    if isinstance(hybrid_threshold, bool) or not isinstance(hybrid_threshold, int) or hybrid_threshold < 1:
      raise ValueError(f"hybrid_threshold must be an integer >= 1, got {hybrid_threshold!r}")
    super().__init__(
      max_iterations=max_iterations,
      split_mode=split_mode,
      max_matrix_dimension=max_matrix_dimension,
      threads_per_block=threads_per_block,
      penalty_policy=penalty_policy,
      decoder=decoder,
    )
    self.hybrid_threshold = hybrid_threshold
    self._warp_max_customers: int = hybrid_threshold

  def _extra_kernel_args(self) -> tuple[Any, ...]:
    """Trailing launch argument: the largest route a warp refines."""
    return (np.int32(self._warp_max_customers),)


__all__: list[str] = [
  "LocalSearchGPURouteThreeOptSegmentedBlock",
  "LocalSearchGPURouteThreeOptWarpBlockHybrid",
  "LocalSearchGPURouteThreeOptWarpPerRoute",
]
