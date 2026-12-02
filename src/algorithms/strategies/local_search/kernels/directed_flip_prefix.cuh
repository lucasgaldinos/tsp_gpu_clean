/**
 * Directed reversal cost for asymmetric (`ATSP`) local search (`DP18-9`, `BUG-140`).
 *
 * Reversing the tour segment `t[x..y]` flips every arc inside it: `t_k -> t_{k+1}` becomes
 * `t_{k+1} -> t_k`, which costs `d(t_{k+1}, t_k)` instead of `d(t_k, t_{k+1})`. On a symmetric
 * matrix the two are equal and the flip is free; on a directed matrix it is not, and the
 * symmetric 2-opt/3-opt deltas misprice the move.
 *
 * With the prefix vector
 *
 *   G_0 = 0,   G_{k+1} = G_k + d(t_{k+1} -> t_k) - d(t_k -> t_{k+1}),
 *
 * the extra cost of reversing the segment `t[x..y]` is `flip(x, y) = G_y - G_x`, an O(1)
 * lookup. `G` is rebuilt once per kernel pass in O(n) with a parallel block scan (the cost of
 * one arc is independent of every other arc, so the whole vector is one inclusive prefix sum).
 *
 * The header is single-role (every including kernel lives in `local_search/kernels/`) and holds
 * only `static __device__` functions: a kernel that never calls them compiles to the same
 * machine code as before, which keeps the symmetric specialisations bit-identical.
 *
 * Values are `int` like every other delta of the 2-opt/3-opt kernels; a tour whose cost
 * exceeds `INT_MAX` is outside the supported range of the whole local-search family.
 *
 * Usage:
 *
 *   #include "directed_flip_prefix.cuh"
 *   directed_flip_prefix_build(tour, g, n, dist, coords, stride, edge_type, use_matrix,
 *                              s_scratch, tid, block_size);   // all threads, then a barrier
 *   int extra = directed_flip(g, x, y);                       // G_y - G_x
 */

#ifndef GPU_DIRECTED_FLIP_PREFIX_CUH
#define GPU_DIRECTED_FLIP_PREFIX_CUH

#include "pairwise_device.cuh"

// Extra cost of reversing `t[x..y]` (`0 <= x <= y <= n - 1`): `G_y - G_x`.
static __device__ __forceinline__ int directed_flip(const int *g, int x, int y)
{
  return g[y] - g[x];
}

// Build `g[0..n-1]` (`G_0 .. G_{n-1}`) for the cyclic or open tour `tour[0..n-1]`.
//
// Every thread of the block must call it (it contains barriers). `tour` is read in global
// memory, so it works for the untiled, tiled and candidate residencies alike as long as the
// global tour is current; `s_scratch` is `block_size` ints of shared memory whose contents are
// destroyed. The last statement is a barrier, so `g` is visible block-wide on return.
//
// Chunked Hillis-Steele inclusive scan: `ceil((n - 1) / block_size)` chunks of
// `log2(block_size)` steps each, carrying the running total between chunks. There is no serial
// `tid == 0` loop over `n`.
static __device__ void directed_flip_prefix_build(
    const int *tour, int *g, int n,
    const int *dist, const double *coords, int dist_stride, int edge_type_code, bool use_matrix,
    int *s_scratch, int tid, int block_size)
{
  int carry = 0; // `G_base`: the prefix value at the first arc of the current chunk
  for (int base = 0; base < n - 1; base += block_size)
  {
    const int arc = base + tid; // arc `arc` joins `tour[arc]` -> `tour[arc + 1]`
    int w = 0;
    if (arc < n - 1)
    {
      const int u = tour[arc];
      const int v = tour[arc + 1];
      w = gpu_edge_distance(v, u, dist, coords, dist_stride, edge_type_code, use_matrix) -
          gpu_edge_distance(u, v, dist, coords, dist_stride, edge_type_code, use_matrix);
    }
    s_scratch[tid] = w;
    __syncthreads();
    for (int offset = 1; offset < block_size; offset <<= 1)
    {
      const int add = tid >= offset ? s_scratch[tid - offset] : 0;
      __syncthreads();
      s_scratch[tid] += add;
      __syncthreads();
    }
    if (arc < n - 1)
    {
      g[arc + 1] = carry + s_scratch[tid];
    }
    carry += s_scratch[block_size - 1]; // padding lanes hold 0, so this is the chunk total
    __syncthreads();
  }
  if (tid == 0)
  {
    g[0] = 0;
  }
  __syncthreads();
}

#endif
