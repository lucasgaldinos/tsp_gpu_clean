/**
 * Shared device primitives for the 3-opt CUDA kernel family (`DP18-1`, `DP18-2`).
 *
 * `three_opt_batch.cu`, `three_opt_multi_move.cu` and `three_opt_single.cu` evaluate the
 * same neighborhood (three 2-opt reconnections plus four pure 3-opt reconnections, seven
 * non-identity cases in total) and differ only in acceptance rule and batching: one
 * steepest move per pass, greedy disjoint multi-move, or one launch per tour. The
 * distance lookup, the cyclic-to-linear rotation mapping, the candidate/exhaustive scan
 * and the in-place reconnection live here so a fix cannot diverge between the kernels.
 *
 * The header lives beside its three consumers because only `local_search/` includes it;
 * the primitives it builds on are shared across roles:
 *   - `gpu_edge_distance` (`pairwise_device.cuh`): matrix or on-the-fly edge cost;
 *   - `two_opt_reverse_segment` (`two_opt_common.cuh`): cooperative segment reversal;
 *   - `block_reduce_argmin_double_int` (`block_reductions.cuh`): warp-shuffle argmin.
 *
 * Reconnection decomposition (`0 <= i0 < j0 < k0 <= k_max`, or `i0 < j0 == k0` for the
 * pure 2-opt sentinel case 1), with S1 = `[i0 + 1, j0]` and S2 = `[j0 + 1, k0]`:
 *   - Case 1 (2-opt):  a -> S1' -> S2  -> f   [step 1]
 *   - Case 2 (2-opt):  a -> S1  -> S2' -> f   [step 2]
 *   - Case 3 (2-opt):  a -> S2' -> S1' -> f   [step 3]
 *   - Case 4 (3-opt):  a -> S1' -> S2' -> f   [steps 1, 2]
 *   - Case 5 (3-opt):  a -> S2  -> S1  -> f   [steps 1, 2, 3]  (orientation-preserving swap)
 *   - Case 6 (3-opt):  a -> S2  -> S1' -> f   [steps 2, 3]
 *   - Case 7 (3-opt):  a -> S2' -> S1  -> f   [steps 1, 3]
 * Steps 1 (`reverse [i0 + 1, j0]`) and 2 (`reverse [j0 + 1, k0]`) touch disjoint ranges;
 * step 3 (`reverse [i0 + 1, k0]`) runs after one barrier.
 *
 * Tie-breaking: anchors are strided over the block (`i = tid, tid + B, ...`), each thread keeps its
 * first minimum (strict `<`), and the election keeps the smallest thread index among equal deltas
 * (`block_reduce_argmin_double_int`). The cross-anchor order is therefore `(i mod B, i)`, not
 * increasing `i`; the two coincide only when the anchor count is at most `B`. The delta of the
 * elected move is always the block minimum.
 *
 * References:
 *   - Lin, S. (1965). "Computer Solutions of the Traveling Salesman Problem." BSTJ 44(10).
 *   - Bentley, J. L. (1992). "Fast Algorithms for Geometric TSP." ORSA J. Comput. 4(4).
 *   - Johnson, D. S., & McGeoch, L. A. (1997). "The TSP: A Case Study in Local Optimization."
 *   - Rocki, K., & Suda, R. (2012, 2013). GPU-accelerated 2-opt and 3-opt TSP local search.
 *   - O'Neil, M. A., & Burtscher, M. (2015). GPGPU-8, pp. 99-108.
 */

#ifndef GPU_THREE_OPT_COMMON_CUH
#define GPU_THREE_OPT_COMMON_CUH

#include "block_reductions.cuh"
#include "pairwise_device.cuh"
#include "two_opt_common.cuh"

/**
 * Compile-time switch (`-DTHREE_OPT_SKIP_TWO_OPT_CASES=1`, set by `LocalSearchGPUTourThreeOpt`):
 * 1 drops the per-triple reconnection cases 2 and 3 from the exhaustive scan. It defaults to 0,
 * the full scan, so a binary built without the option matches `skip_redundant_two_opt_cases=False`.
 */
#ifndef THREE_OPT_SKIP_TWO_OPT_CASES
#define THREE_OPT_SKIP_TWO_OPT_CASES 0
#endif

/**
 * Compile-time topology specialisation (`DP18-8`, `-DTHREE_OPT_OPEN_PATH=<0|1|2>`, set by
 * `LocalSearchGPUTourThreeOpt`): 0 is the cycle and the depot-bounded route (the runtime
 * `has_depot_endpoints` flag still separates them), 1 an open path with `tour[0]` fixed, 2 an open
 * path with a free start. An open path is a cycle closed by a virtual edge of cost 0
 * (`analysis-3opt.md` section 8.3): at `k == n - 1` every distance to `f` is 0 and
 * `edge_buf[n - 1] == 0`; the free start adds the anchor `i == -1`, whose `a` is virtual, so every
 * distance to `a` and `d_ab` are 0. Every open branch is guarded by this constant, so with 0 the
 * compiler removes it and the cycle binary is the one built without the option.
 */
#ifndef THREE_OPT_OPEN_PATH
#define THREE_OPT_OPEN_PATH 0
#endif

/**
 * Compile-time switch for sparse position maps (`Task 18.6`, `three_opt_route_steepest.cu`): 1 lets the
 * candidate scan skip a neighbour whose `pos` entry is negative, i.e. a node that is not part of the
 * route being refined (the depot, or a customer of another route). Tour kernels map every node of a full
 * tour and never see a negative entry, so they keep the default 0 and their machine code is unchanged.
 */
#ifndef THREE_OPT_SPARSE_POSITIONS
#define THREE_OPT_SPARSE_POSITIONS 0
#endif

/**
 * Compile-time specialisation for asymmetric instances (`DP18-9`, `BUG-140`,
 * `-DTHREE_OPT_DIRECTED=1`, set by `LocalSearchGPUTourThreeOptAsymmetric`). Each kernel is built twice
 * from one source; the symmetric expansion of every macro below is the text the kernels carried before
 * the specialisation existed, so the symmetric machine code does not change.
 *
 * Directed build, full cyclic tours only (`THREE_OPT_OPEN_PATH == 0`, no depot endpoints; the host rejects
 * every other topology). Segments S1 = `[i + 1, j]` and S2 = `[j + 1, k]`; a reversed segment turns its
 * arcs around, which `directed_flip_prefix.cuh` prices in O(1) as `G_y - G_x`:
 *   - `THREE_OPT_FLIP(g, x, y)`: the flip cost of `tour[x..y]`; `0` when symmetric, where it is free.
 *     S1 flips in cases 1, 4, 6; S2 in cases 2, 4, 7; the block `[i + 1, k]` in case 3; nothing in case 5.
 *   - `THREE_OPT_BACK(fwd, dist, u, v)`: the arc `u -> v` for the cases that read a segment end backwards
 *     (`e -> b`, `e -> c`, `d -> b`); symmetric builds reuse the forward value `fwd`.
 *   - `THREE_OPT_SKIP_IDENTITY`: case 3 at `(i, k) = (0, n - 1)` reverses everything but `tour[0]`, the same
 *     cycle read backwards: the identity move on a symmetric matrix, a different tour on a directed one.
 *   - `THREE_OPT_CANDIDATES_ALLOWED`: directed pruning would need outgoing and incoming candidate lists, so
 *     the directed build always scans exhaustively. Its `positions` argument is repurposed as the
 *     per-route `G` buffer (`n` ints per route), so the kernel ABI does not change.
 */
#ifdef THREE_OPT_DIRECTED
#define THREE_OPT_FLIP(g, x, y) directed_flip((g), (x), (y))
#define THREE_OPT_BACK(fwd, dist, u, v) (dist)((u), (v))
#define THREE_OPT_SKIP_IDENTITY(i, k, n) false
#define THREE_OPT_CANDIDATES_ALLOWED false
#define THREE_OPT_POS_BUFFER(use_cand, buf, off) ((buf) + (off))
#else
#define THREE_OPT_FLIP(g, x, y) 0
#define THREE_OPT_BACK(fwd, dist, u, v) (fwd)
#define THREE_OPT_SKIP_IDENTITY(i, k, n) ((i) == 0 && (k) == (n) - 1)
#define THREE_OPT_CANDIDATES_ALLOWED true
#define THREE_OPT_POS_BUFFER(use_cand, buf, off) ((use_cand) ? ((buf) + (off)) : nullptr)
#endif

/**
 * Compile-time distance-source specialisation (`Task 18.6`, `-DTHREE_OPT_MATRIX_ONLY=1`, set by the intra-route
 * kernel when the launch carries a dense matrix): 1 drops the coordinate branch of `gpu_edge_distance`, so every one of
 * the nine edge lookups per cut triple is a single load and the kernel does not carry nine copies of the double-precision
 * metric code (172 -> 126 registers, which raises resident warps; measured in `Task 18.6`). It defaults to 0, the
 * runtime `use_matrix` branch, so the tour kernels keep their machine code.
 */
#ifndef THREE_OPT_MATRIX_ONLY
#define THREE_OPT_MATRIX_ONLY 0
#endif

/** Edge-cost accessor bound to one launch's operands (`gpu_edge_distance`). */
struct ThreeOptDist
{
    const int *distances;
    const double *coords;
    int stride;
    int edge_type_code;
    bool use_matrix;

    __device__ __forceinline__ int operator()(int u, int v) const
    {
#if THREE_OPT_MATRIX_ONLY
        return (u == v) ? 0 : distances[(size_t)u * (size_t)stride + (size_t)v];
#else
        return gpu_edge_distance(u, v, distances, coords, stride, edge_type_code, use_matrix);
#endif
    }
};

/** Edge cost that is 0 when an endpoint is the virtual city (`virtual_end`), else `dist(u, v)`. */
static __device__ __forceinline__ int three_opt_edge(const ThreeOptDist &dist, bool virtual_end, int u, int v)
{
    if constexpr (THREE_OPT_OPEN_PATH == 0)
    {
        return dist(u, v);
    }
    else
    {
        return virtual_end ? 0 : dist(u, v);
    }
}

/** Per-thread steepest candidate: `delta` plus the cuts `(i, j, k)` and the reconnection case. */
struct ThreeOptSlots
{
    int *delta;
    int *i;
    int *j;
    int *k;
    int *move_case;
};

/** Carve the five per-thread candidate arrays out of dynamic shared memory. */
static __device__ __forceinline__ ThreeOptSlots three_opt_slots(int *base, int block_size)
{
    ThreeOptSlots s;
    s.delta = base;
    s.i = base + block_size;
    s.j = base + 2 * block_size;
    s.k = base + 3 * block_size;
    s.move_case = base + 4 * block_size;
    return s;
}

/** Keep the steepest (most negative) move found by this thread. */
static __device__ __forceinline__ void three_opt_consider(
    ThreeOptSlots s, int tid, int i0, int j0, int k0, int case_id, int delta)
{
    if (delta < s.delta[tid])
    {
        s.delta[tid] = delta;
        s.i[tid] = i0;
        s.j[tid] = j0;
        s.k[tid] = k0;
        s.move_case[tid] = case_id;
    }
}

/**
 * Map a pure 3-opt move given in cyclic cut order (i -> j_cyc -> k_cyc -> i) onto the
 * canonical sorted cuts `0 <= i0 < j0 < k0 < n`. Rotating the three cut points permutes
 * cases {4, 6, 7} cyclically and fixes case 5 (the C_3 rotation isomorphism).
 */
static __device__ __forceinline__ void three_opt_consider_cyclic(
    ThreeOptSlots s, int tid, int i, int j_cyc, int k_cyc, int cyc_case, int delta)
{
    if (delta >= s.delta[tid])
    {
        return;
    }
    int i0, j0, k0, lin_case;
    if (i < j_cyc && j_cyc < k_cyc)
    {
        i0 = i;
        j0 = j_cyc;
        k0 = k_cyc;
        lin_case = cyc_case;
    }
    else if (k_cyc < i && i < j_cyc)
    {
        i0 = k_cyc;
        j0 = i;
        k0 = j_cyc;
        lin_case = (cyc_case == 4) ? 6 : (cyc_case == 6) ? 7 : (cyc_case == 7) ? 4 : 5;
    }
    else
    {
        i0 = j_cyc;
        j0 = k_cyc;
        k0 = i;
        lin_case = (cyc_case == 4) ? 7 : (cyc_case == 7) ? 6 : (cyc_case == 6) ? 4 : 5;
    }
    s.delta[tid] = delta;
    s.i[tid] = i0;
    s.j[tid] = j0;
    s.k[tid] = k0;
    s.move_case[tid] = lin_case;
}

/**
 * Evaluate one pure 3-opt reconnection anchored at cut `i`, pruned by an exact lower bound.
 *
 * `base_new = d(a, v1) + d(b, v2) - d(a, b)` already holds two of the three new edges;
 * the third one joins the segment ends that the case leaves unmatched. Distances are
 * non-negative, so `base_new - edge[j] - edge[k]` bounds the delta from below and the
 * third distance is only fetched when the move can still beat the thread's best.
 */
static __device__ __forceinline__ void three_opt_try_cyclic(
    const ThreeOptDist &dist, const int *tour_buf, const int *edge_buf, int n,
    ThreeOptSlots s, int tid, int i, int base_new, int j_cyc, int k_cyc, int cyc_case)
{
    const int lb = base_new - edge_buf[j_cyc] - edge_buf[k_cyc];
    if (lb >= s.delta[tid])
    {
        return;
    }
    const int j_next = (j_cyc + 1 < n) ? (j_cyc + 1) : 0;
    const int k_next = (k_cyc + 1 < n) ? (k_cyc + 1) : 0;
    int x, y;
    if (cyc_case == 4)
    {
        x = tour_buf[j_next];
        y = tour_buf[k_next];
    }
    else if (cyc_case == 6)
    {
        x = tour_buf[j_cyc];
        y = tour_buf[k_cyc];
    }
    else
    {
        x = tour_buf[j_cyc];
        y = tour_buf[k_next];
    }
    three_opt_consider_cyclic(s, tid, i, j_cyc, k_cyc, cyc_case, lb + dist(x, y));
}

/** Evaluate the valid cyclic reconnections anchored at `i` with new edges `(a, v1)`, `(b, v2)`. */
static __device__ __forceinline__ void three_opt_eval_cyclic_pair(
    const ThreeOptDist &dist, const int *tour_buf, const int *edge_buf, int n,
    ThreeOptSlots s, int tid, int i, int d_ab, int p1, int d_av1, int p2, int d_bv2)
{
    if constexpr (THREE_OPT_SPARSE_POSITIONS)
    {
        if (p1 < 0 || p2 < 0)
        {
            return;
        }
    }
    const int rel1 = (p1 >= i) ? (p1 - i) : (p1 - i + n);
    const int rel2 = (p2 >= i) ? (p2 - i) : (p2 - i + n);
    const int base_new = d_av1 + d_bv2 - d_ab;
    const int p1_prev = (p1 > 0) ? (p1 - 1) : (n - 1);
    const int p2_prev = (p2 > 0) ? (p2 - 1) : (n - 1);

    if (rel1 >= 2 && rel1 < rel2)
    {
        three_opt_try_cyclic(dist, tour_buf, edge_buf, n, s, tid, i, base_new, p1, p2, 4);
        three_opt_try_cyclic(dist, tour_buf, edge_buf, n, s, tid, i, base_new, p1_prev, p2, 5);
        three_opt_try_cyclic(dist, tour_buf, edge_buf, n, s, tid, i, base_new, p1_prev, p2_prev, 6);
    }
    else if (rel1 >= 2 && rel1 == rel2)
    {
        // v1 == v2: relocate that single city between a and b (Or-opt-1, case 5).
        three_opt_try_cyclic(dist, tour_buf, edge_buf, n, s, tid, i, base_new, p1_prev, p1, 5);
    }
    else if (rel2 >= 2 && rel2 < rel1)
    {
        three_opt_try_cyclic(dist, tour_buf, edge_buf, n, s, tid, i, base_new, p2_prev, p1, 7);
    }
}

/**
 * Candidate-list neighborhood of anchor `i` (open cyclic tours only): every 2-opt move
 * adding `(a, v1)` with `v1` in `N_k(a)`, plus the pure 3-opt moves whose two new edges at
 * `a` and `b` both come from candidate lists and satisfy the gain criterion
 * `d(a, v1) < d(a, b)` or `d(b, v2) < d(a, b)` (Lin & Kernighan; Johnson & McGeoch, 1997).
 * Lists are sorted by distance, so each pass exits at the first neighbour past the bound.
 */
static __device__ __forceinline__ void three_opt_scan_candidates_at(
    const ThreeOptDist &dist, const int *tour_buf, const int *edge_buf, int n,
    const int *candidates, int cand_k, int inner_k, const int *pos,
    ThreeOptSlots s, int tid, int i)
{
    const int a = tour_buf[i];
    const int b = tour_buf[(i + 1 < n) ? (i + 1) : 0];
    const int d_ab = edge_buf[i];
    const int *cand_a = candidates + (size_t)a * (size_t)cand_k;
    const int *cand_b = candidates + (size_t)b * (size_t)cand_k;
    const int eff_inner = (inner_k > 0 && inner_k < cand_k) ? inner_k : cand_k;

    // 1. Seed with the 2-opt moves (a strict subset of the 3-opt neighborhood).
    for (int r1 = 0; r1 < cand_k; ++r1)
    {
        const int v1 = cand_a[r1];
        const int p1 = pos[v1];
        if (p1 > i + 1 && !(i == 0 && p1 == n - 1))
        {
            const int lb2 = dist(a, v1) - d_ab - edge_buf[p1];
            if (lb2 < s.delta[tid])
            {
                const int d_node = tour_buf[(p1 + 1 < n) ? (p1 + 1) : 0];
                three_opt_consider(s, tid, i, p1, p1, 1, lb2 + dist(b, d_node));
            }
        }
    }

    // 2. Pass A: gain criterion on the edge at `a`.
    for (int r1 = 0; r1 < cand_k; ++r1)
    {
        const int v1 = cand_a[r1];
        const int d_av1 = dist(a, v1);
        if (d_av1 >= d_ab)
        {
            break;
        }
        const int p1 = pos[v1];
        for (int r2 = 0; r2 < eff_inner; ++r2)
        {
            const int v2 = cand_b[r2];
            three_opt_eval_cyclic_pair(
                dist, tour_buf, edge_buf, n, s, tid, i, d_ab, p1, d_av1, pos[v2], dist(b, v2));
        }
    }

    // 3. Pass B: gain criterion on the edge at `b` only, so pass A never repeats a pair.
    for (int r2 = 0; r2 < cand_k; ++r2)
    {
        const int v2 = cand_b[r2];
        const int d_bv2 = dist(b, v2);
        if (d_bv2 >= d_ab)
        {
            break;
        }
        const int p2 = pos[v2];
        for (int r1 = 0; r1 < eff_inner; ++r1)
        {
            const int v1 = cand_a[r1];
            const int d_av1 = dist(a, v1);
            if (d_av1 < d_ab)
            {
                continue;
            }
            three_opt_eval_cyclic_pair(dist, tour_buf, edge_buf, n, s, tid, i, d_ab, pos[v1], d_av1, p2, d_bv2);
        }
    }
}

/**
 * Pure 2-opt reconnection of case 1 at cuts `(i, j)` (`j > i + 1`), the sentinel `k == j` that precedes the
 * `k` loop of `three_opt_scan_exhaustive_at`. `a_virtual` marks the free-start virtual `a` (`THREE_OPT_OPEN_PATH == 2`).
 * Extracted so the intra-route kernels, which split the triple space instead of striding the anchors, price the
 * move with the arithmetic of the tour kernels.
 */
static __device__ __forceinline__ void three_opt_eval_two_opt_pair(
    const ThreeOptDist &dist, ThreeOptSlots s, int tid, int i, int j, bool a_virtual, int a, int b, int c, int d,
    int d_ab, int d_cd, int flip_s1)
{
    three_opt_consider(
        s, tid, i, j, j, 1, three_opt_edge(dist, a_virtual, a, c) + dist(b, d) - d_ab - d_cd + flip_s1);
}

/**
 * Price the reconnection cases `2..7` of the cut triples `(i, j, k)` for `k_first <= k <= k_last` (the `k` loop of
 * `three_opt_scan_exhaustive_at`). The caller owns the per-anchor values `(a, b, d_ab)` and the per-pair values
 * `(c, d, d_cd, flip_s1, old_ab_cd = d_ab + d_cd)`, so a thread that walks consecutive triples loads them once per
 * `i` and per `j` and hands over the sub-range of `k` it owns. Strict `<` in `three_opt_consider` keeps the first
 * minimum in `(i, j, k, case)` order.
 */
static __device__ __forceinline__ void three_opt_eval_k_range(
    const ThreeOptDist &dist, const int *tour_buf, const int *edge_buf, int n, bool has_depot_endpoints,
    ThreeOptSlots s, int tid, int i, int j, int k_first, int k_last, bool a_virtual, int a, int b, int c, int d,
    int d_ab, int d_cd, int old_ab_cd, int flip_s1, const int *g)
{
    for (int k = k_first; k <= k_last; ++k)
    {
        const bool f_virtual = (THREE_OPT_OPEN_PATH != 0) && (k == n - 1);
        const int e = tour_buf[k];
        const int f = tour_buf[(k + 1 < n) ? (k + 1) : 0];
        const int d_ef = edge_buf[k];
        const int old3 = old_ab_cd + d_ef;
        const int d_ae = three_opt_edge(dist, a_virtual, a, e);
        const int d_be = dist(b, e);
        const int d_ce = dist(c, e);
        const int d_cf = three_opt_edge(dist, f_virtual, c, f);
        const int d_ad = three_opt_edge(dist, a_virtual, a, d);
        const int d_bd = dist(b, d);
        const int flip_s2 = THREE_OPT_FLIP(g, j + 1, k);

        if (!THREE_OPT_SKIP_TWO_OPT_CASES)
        {
            if (k > j + 1)
            {
                three_opt_consider(
                    s, tid, i, j, k, 2, d_ce + three_opt_edge(dist, f_virtual, d, f) - d_cd - d_ef + flip_s2);
            }
            if ((THREE_OPT_OPEN_PATH == 0)
                    ? (has_depot_endpoints || !THREE_OPT_SKIP_IDENTITY(i, k, n))
                    : (THREE_OPT_OPEN_PATH == 1 || !(i < 0 && k == n - 1)))
            {
                three_opt_consider(
                    s, tid, i, j, k, 3,
                    d_ae + three_opt_edge(dist, f_virtual, b, f) - d_ab - d_ef + THREE_OPT_FLIP(g, i + 1, k));
            }
        }
        three_opt_consider(
            s, tid, i, j, k, 4,
            three_opt_edge(dist, a_virtual, a, c) + d_be + three_opt_edge(dist, f_virtual, d, f) - old3 + flip_s1 +
                flip_s2);
        three_opt_consider(s, tid, i, j, k, 5, d_ad + THREE_OPT_BACK(d_be, dist, e, b) + d_cf - old3);
        three_opt_consider(
            s, tid, i, j, k, 6,
            d_ad + THREE_OPT_BACK(d_ce, dist, e, c) + three_opt_edge(dist, f_virtual, b, f) - old3 + flip_s1);
        three_opt_consider(s, tid, i, j, k, 7, d_ae + THREE_OPT_BACK(d_bd, dist, d, b) + d_cf - old3 + flip_s2);
    }
}

/**
 * Exhaustive neighborhood of anchor `i`: every `i < j < k <= k_max` and all seven cases.
 *
 * Scan order (strict `<` in `three_opt_consider` keeps the first minimum): within the anchor,
 * `(j, k, case)` increases, with case 1 at `k = j` placed before the `k` loop. With
 * `THREE_OPT_SKIP_TWO_OPT_CASES == 1` the per-triple cases 2 and 3 are not evaluated (case 1
 * stays). The flag is a compile-time constant, so the skipped code does not exist in the binary.
 *
 * With `THREE_OPT_OPEN_PATH != 0` the wrap-around neighbour `f` of `k == n - 1` is the virtual city
 * (`edge_buf[n - 1] == 0`, every distance to it 0), and `THREE_OPT_OPEN_PATH == 2` also allows `i == -1`,
 * whose `a` is the virtual city (`d_ab == 0`, every distance to it 0). Case 3 at `(i == -1, k == n - 1)`
 * only mirrors the path, like `(0, n - 1)` mirrors a cycle, so it is skipped; a fixed start never
 * has that identity because `tour[0]` is not cut away from its virtual predecessor.
 */
static __device__ __forceinline__ void three_opt_scan_exhaustive_at(
    const ThreeOptDist &dist, const int *tour_buf, const int *edge_buf, int n, bool has_depot_endpoints,
    ThreeOptSlots s, int tid, int i, int k_max, const int *g)
{
    bool a_virtual = false;
    if constexpr (THREE_OPT_OPEN_PATH == 2)
    {
        a_virtual = (i < 0);
    }
    const int a = tour_buf[a_virtual ? 0 : i];
    const int b = tour_buf[i + 1];
    const int d_ab = a_virtual ? 0 : edge_buf[i];

    for (int j = i + 1; j <= k_max - 1; ++j)
    {
        const int c = tour_buf[j];
        const int d = tour_buf[j + 1];
        const int d_cd = edge_buf[j];
        const int flip_s1 = THREE_OPT_FLIP(g, i + 1, j);
        if (j > i + 1)
        {
            three_opt_eval_two_opt_pair(dist, s, tid, i, j, a_virtual, a, b, c, d, d_ab, d_cd, flip_s1);
        }
        const int old_ab_cd = d_ab + d_cd;
        three_opt_eval_k_range(
            dist, tour_buf, edge_buf, n, has_depot_endpoints, s, tid, i, j, j + 1, k_max, a_virtual, a, b, c, d, d_ab,
            d_cd, old_ab_cd, flip_s1, g);
    }
}

/**
 * Block-wide neighborhood scan: fills each thread's steepest candidate in `s[tid]`.
 *
 * `edge_buf[idx] = d(tour[idx], tour[(idx + 1) % n])` is precomputed once so every
 * removed-edge cost is a load. Anchors are strided over the block (`i = tid, tid + B, ...`).
 * Ends with a barrier so the caller can elect a winner immediately.
 */
static __device__ __forceinline__ void three_opt_scan_neighborhood(
    const ThreeOptDist &dist, const int *tour_buf, int *edge_buf, int n, bool has_depot_endpoints,
    bool use_candidates, const int *candidates, int cand_k, int inner_k, int *pos,
    ThreeOptSlots s, int tid, int block_size)
{
#ifdef THREE_OPT_DIRECTED
    // Directed build (`DP18-9`): `pos` is the per-route `G` buffer (`THREE_OPT_POS_BUFFER`, the kernel's
    // `positions` argument) and `s.move_case` is idle scratch until the slots are initialised below.
    // `directed_flip_prefix_build` reads the current `tour_buf` and ends in a barrier.
    directed_flip_prefix_build(
        tour_buf, pos, n, dist.distances, dist.coords, dist.stride, dist.edge_type_code, dist.use_matrix,
        s.move_case, tid, block_size);
#endif
    const int edge_limit = has_depot_endpoints ? (n - 1) : n;
    for (int idx = tid; idx < edge_limit; idx += block_size)
    {
        // Open path: the wrap-around edge `(n - 1, 0)` is the virtual edge, cost 0.
        edge_buf[idx] = three_opt_edge(
            dist, (THREE_OPT_OPEN_PATH != 0) && (idx == n - 1), tour_buf[idx], tour_buf[(idx + 1 < n) ? (idx + 1) : 0]);
    }
    s.delta[tid] = 0;
    s.i[tid] = -1;
    s.j[tid] = -1;
    s.k[tid] = -1;
    s.move_case[tid] = 0;

    // Candidate lists model the wrap-around edge, so open paths always take the exhaustive scan.
    if (THREE_OPT_OPEN_PATH == 0 && use_candidates)
    {
        for (int idx = tid; idx < n; idx += block_size)
        {
            pos[tour_buf[idx]] = idx;
        }
        __syncthreads();
        for (int i = tid; i < n; i += block_size)
        {
            three_opt_scan_candidates_at(dist, tour_buf, edge_buf, n, candidates, cand_k, inner_k, pos, s, tid, i);
        }
    }
    else
    {
        __syncthreads();
        const int k_max = has_depot_endpoints ? (n - 2) : (n - 1);
        // A free-start open path adds the anchor `i == -1` (virtual `a`); anchors stay strided over the block.
        const int first_anchor = (THREE_OPT_OPEN_PATH == 2) ? -1 : 0;
        for (int i = first_anchor + tid; i <= k_max - 2; i += block_size)
        {
            three_opt_scan_exhaustive_at(dist, tour_buf, edge_buf, n, has_depot_endpoints, s, tid, i, k_max, pos);
        }
    }
    __syncthreads();
}

/**
 * Cooperatively apply reconnection `move_case` (`1..7`) at cuts `(mi, mj, mk)` in place.
 *
 * Residency follows the `TOUR_AT`/`TOUR_SET` contract of `two_opt_reverse_segment`:
 * `shmem_tour` edits the shared copy `s_tour`, otherwise every read and write goes to the
 * global `tour` through an empty tile window (`tile_start > tile_end`).
 */
static __device__ __forceinline__ void three_opt_apply_reconnection(
    int *tour, int *s_tour, bool shmem_tour, int mi, int mj, int mk, int move_case,
    int tid, int block_size)
{
    const bool tiled = !shmem_tour;
    const int seg_start = mi + 1;
    if (move_case == 1 || move_case == 4 || move_case == 5 || move_case == 7)
    {
        two_opt_reverse_segment(tour, s_tour, tiled, 1, 0, seg_start, mj, tid, block_size);
    }
    if (move_case == 2 || move_case == 4 || move_case == 5 || move_case == 6)
    {
        two_opt_reverse_segment(tour, s_tour, tiled, 1, 0, mj + 1, mk, tid, block_size);
    }
    __syncthreads();

    if (move_case == 3 || move_case == 5 || move_case == 6 || move_case == 7)
    {
        two_opt_reverse_segment(tour, s_tour, tiled, 1, 0, seg_start, mk, tid, block_size);
        __syncthreads();
    }
}

/**
 * Elect the steepest candidate of the block and broadcast it.
 *
 * Returns the winning thread index (smallest index on equal deltas) and stores its delta
 * in `*best_delta`; the caller reads the cuts from `s[winner]`. int32 deltas are exact in
 * the double used by `block_reduce_argmin_double_int`. Ends with a barrier, so the result
 * is valid for every thread.
 */
static __device__ __forceinline__ int three_opt_elect_best(ThreeOptSlots s, int tid, int *best_delta)
{
    __shared__ double s_red_vals[32];
    __shared__ int s_red_idxs[32];
    __shared__ int s_winner;
    __shared__ int s_best;

    double val = (double)s.delta[tid];
    int idx = tid;
    block_reduce_argmin_double_int(val, idx, s_red_vals, s_red_idxs);
    if (tid == 0)
    {
        s_winner = idx;
        s_best = (int)val;
    }
    __syncthreads();
    *best_delta = s_best;
    return s_winner;
}

#endif // GPU_THREE_OPT_COMMON_CUH
