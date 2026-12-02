/**
 * Shared device primitives for the batched 2-opt CUDA kernels (`DP10-19`).
 *
 * `two_opt_batch.cu` and `two_opt_multi_move.cu` evaluate the exact same 2-opt
 * neighborhood: they differ only in how many disjoint improving moves they apply per
 * pass (one steepest move versus every non-overlapping move). The arithmetic, the
 * shared-memory tiling rule and the per-thread best-move bookkeeping are therefore one
 * single source of truth, kept here so a fix to the delta cannot diverge between the
 * two kernels.
 *
 * Contract of `TOUR_AT`/`TOUR_SET`: they are macros, so they read the caller's locals.
 * Every including kernel must define, before use:
 *
 *   - `bool tiled`, `int tile_start`, `int tile_end`;
 *   - `int *s_tour` (shared memory: `n` slots when untiled, `tile_size + 1` when tiled);
 *   - `int *tour` (this block's route in global memory).
 *
 * Usage:
 *
 *   #include "two_opt_common.cuh"
 *   extern "C" __global__ void my_kernel(...) { ... TOUR_AT(left) ... }
 */

#ifndef GPU_TWO_OPT_COMMON_CUH
#define GPU_TWO_OPT_COMMON_CUH

#include "directed_flip_prefix.cuh"
#include "pairwise_device.cuh"

//: Tour positions cached per shared-memory tile when `n` exceeds the full-tour budget.
#define TWO_OPT_TILE_SIZE 2048

// Compile-time specialisation for asymmetric instances (`DP18-9`, `BUG-140`).
//
// The host compiles each 2-opt kernel twice from the same source: once as is (symmetric) and
// once with `-DTWO_OPT_DIRECTED=1` (`LocalSearchGPUTourTwoOptAsymmetric`). The symmetric
// expansion of every macro below is exactly the text the kernels carried before the
// specialisation existed, so the symmetric machine code does not change.
//
// Directed build, cyclic full tours only (the host rejects every other topology):
//   - `TWO_OPT_FLIP(g, i, j)`: cost of flipping the arcs inside `tour[i + 1..j]`, `G_j - G_{i+1}`
//     of `directed_flip_prefix.cuh`; `0` when symmetric, where the flip is free.
//   - `TWO_OPT_SKIP_IDENTITY`: the pair `(0, n - 1)` reverses `tour[1..n - 1]`, which is the
//     identity move on a symmetric matrix (same cycle read backwards) but a different directed
//     tour, so only the symmetric build skips it.
//   - `TWO_OPT_CANDIDATES_ALLOWED`: directed pruning would need outgoing and incoming
//     candidate lists, so the directed build always scans exhaustively. Its `positions`
//     argument is repurposed as the per-route `G` buffer (`n` ints per route).
#ifdef TWO_OPT_DIRECTED
#define TWO_OPT_FLIP(g, i, j) directed_flip((g), (i) + 1, (j))
#define TWO_OPT_SKIP_IDENTITY(cyc, i, j, n) false
#define TWO_OPT_CANDIDATES_ALLOWED false
#else
#define TWO_OPT_FLIP(g, i, j) 0
#define TWO_OPT_SKIP_IDENTITY(cyc, i, j, n) (((cyc) && (i) == 0 && (j) == (n) - 1) || ((i) == -1 && (j) == (n) - 1))
#define TWO_OPT_CANDIDATES_ALLOWED true
#endif

// Accessor macros used by the tiled scan (`Task 10.18`). When `tiled` is false the
// whole tour lives in `s_tour[n]`; otherwise only `s_tour[TWO_OPT_TILE_SIZE + 1]`
// holds the current window and out-of-window reads fall back to global memory.
#define TOUR_AT(idx) \
  (tiled ? (((idx) >= tile_start && (idx) <= tile_end) ? s_tour[(idx) - tile_start] : tour[(idx)]) : s_tour[(idx)])

#define TOUR_SET(idx, value)                      \
  do                                              \
  {                                               \
    int _pos = (idx);                             \
    int _val = (value);                           \
    if (!tiled)                                   \
    {                                             \
      s_tour[_pos] = _val;                        \
    }                                             \
    else                                          \
    {                                             \
      tour[_pos] = _val;                          \
      if (_pos >= tile_start && _pos <= tile_end) \
      {                                           \
        s_tour[_pos - tile_start] = _val;         \
      }                                           \
    }                                             \
  } while (0)

// Exact 2-opt delta for breaking edges (a, b) and (c, d), where `a`/`b` are
// `tour[i]`/`tour[i + 1]` and `c`/`d` are `tour[j]`/`tour[j + 1]`.
// `row_a`/`row_b` alias `dist` rows in dense-matrix mode (`dist_stride` is the
// problem dimension, which can differ from sub-route width `n`); coordinate mode
// evaluates `gpu_pairwise_distance` on the fly (`DP10-19`, `BUG-107`).
static __device__ __forceinline__ int two_opt_delta(
    int a, int b, int d_ab, int c, int d,
    const int *row_a, const int *row_b,
    const int *dist, const double *coords, int dist_stride, int edge_type_code, bool use_matrix)
{
  if (use_matrix)
  {
    int old_dist = d_ab + dist[(size_t)c * (size_t)dist_stride + (size_t)d];
    int new_dist = row_a[c] + row_b[d];
    return new_dist - old_dist;
  }
  int old_dist = d_ab + gpu_pairwise_distance(c, d, nullptr, coords, dist_stride, edge_type_code);
  int new_dist = gpu_pairwise_distance(a, c, nullptr, coords, dist_stride, edge_type_code) + gpu_pairwise_distance(b, d, nullptr, coords, dist_stride, edge_type_code);
  return new_dist - old_dist;
}

// Topology-aware 2-opt delta supporting cyclic tours, depot-bounded
// routes (`has_depot_endpoints`), and open paths (`!has_depot_endpoints && !is_cyclic`), including
// open prefix reversals (`i == -1`: `tour[0..j]`) and suffix reversals (`j == n - 1`:
// `tour[i+1..n-1]`, `BUG-107`).
static __device__ __forceinline__ int two_opt_delta_topology(
    int i, int j, int n,
    bool has_depot_endpoints, bool is_cyclic,
    int a, int b, int d_ab, int c, int d,
    const int *row_a, const int *row_b,
    const int *dist, const double *coords, int dist_stride, int edge_type_code, bool use_matrix)
{
  if (i < 0)
  {
    int d_bd = use_matrix
                   ? row_b[d]
                   : gpu_pairwise_distance(b, d, nullptr, coords, dist_stride, edge_type_code);
    int d_cd = use_matrix
                   ? dist[(size_t)c * (size_t)dist_stride + (size_t)d]
                   : gpu_pairwise_distance(c, d, nullptr, coords, dist_stride, edge_type_code);
    return d_bd - d_cd;
  }
  if (!has_depot_endpoints && !is_cyclic && j == n - 1)
  {
    int d_ac = use_matrix
                   ? row_a[c]
                   : gpu_pairwise_distance(a, c, nullptr, coords, dist_stride, edge_type_code);
    return d_ac - d_ab;
  }
  return two_opt_delta(a, b, d_ab, c, d, row_a, row_b, dist, coords, dist_stride, edge_type_code, use_matrix);
}

// Keep the steepest (most negative) delta of this thread.
static __device__ __forceinline__ void two_opt_consider(
    int i, int j, int delta, int *s_deltas, int *s_swap_i, int *s_swap_j, int tid)
{
  if (delta < s_deltas[tid])
  {
    s_deltas[tid] = delta;
    s_swap_i[tid] = i;
    s_swap_j[tid] = j;
  }
}

// Cooperatively reverse `tour[left..right]` across the whole thread block.
//
// Pair `k` swaps positions `(left + k, right - k)`; the pairs are mutually disjoint, so
// every thread owns distinct slots and no barrier is needed inside the loop. Callers
// issue `__syncthreads()` afterwards, before any thread reads the reversed range.
//
// The parameter names are the `TOUR_AT`/`TOUR_SET` contract, so one body serves every
// residency of the tour:
//   - untiled shared copy:   `tiled = false` (`s_tour` holds all `n` positions);
//   - tiled window:          `tiled = true` with the live `[tile_start, tile_end]`;
//   - global memory only:    `tiled = true` with an empty window (`tile_start > tile_end`),
//     which routes every read and write to `tour`. Candidate mode uses this because it
//     never caches the tour, and `s_tour` then aliases the delta buffers and must not be
//     touched.
static __device__ __forceinline__ void two_opt_reverse_segment(
    int *tour, int *s_tour, bool tiled, int tile_start, int tile_end,
    int left, int right, int tid, int block_size)
{
  const int num_swaps = (right - left + 1) / 2;
  for (int k = tid; k < num_swaps; k += block_size)
  {
    const int tmp = TOUR_AT(left + k);
    TOUR_SET(left + k, TOUR_AT(right - k));
    TOUR_SET(right - k, tmp);
  }
}

#endif
