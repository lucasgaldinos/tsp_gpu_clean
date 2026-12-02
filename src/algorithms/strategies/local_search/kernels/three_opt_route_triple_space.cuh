/**
 * Linear index space of the cut triples of one route, for the intra-route 3-opt kernels (`Task 18.6`, `DP18-3`).
 *
 * A route of `K` customers (`K = s`, both for the closed `[0, c_1, ..., c_s, 0]` and the open `[0, c_1, ..., c_s]`
 * form) has the cut triples `0 <= i < j < k <= K`, `C(K + 1, 3)` of them. The tour kernels stride only the first cut
 * `i` over the threads, so a route of `m` customers keeps `m - 1` threads busy with triangular work and a block
 * wider than the route idles. Here the triples are numbered `0 .. C(K + 1, 3) - 1` in lexicographic `(i, j, k)` order
 * and any contiguous slice of that number line is a self-contained job: a warp splits one route over its lanes, a
 * block splits all routes of an individual over its threads (`intra_route_three_opt.cuh`).
 *
 * Tie order. A move is the pair `(triple, case)`; its `rank_case = 8 * triple_rank + case` is the position a
 * sequential lexicographic scan `(i, j, k, case)` would reach it at, with case 1 (the 2-opt of the cuts `(i, j)`,
 * `k = j` in `three_opt_scan_exhaustive_at`) attached to the triple `(i, j, j + 1)` and ordered before cases `2..7`.
 * The elected move is the minimum of the tuple `(delta, rank_case)`: a warp compares the tuple field by field after a
 * `__shfl_xor_sync`, a block elects the steepest delta with one `atomicMin` and then the smallest 64-bit `rank_case`
 * among the moves of that delta with a second one. The delta and the rank are never packed into one word, so the route
 * length is limited by the `O(K^3)` scan, not by a key width. `anchor_best_exhaustive` (CPU) scans in the same order.
 *
 * The per-triple arithmetic is `three_opt_eval_k_range` / `three_opt_eval_two_opt_pair` of `three_opt_common.cuh`,
 * the code the tour kernels run, so a delta cannot diverge between kernels.
 */

#ifndef GPU_THREE_OPT_ROUTE_TRIPLE_SPACE_CUH
#define GPU_THREE_OPT_ROUTE_TRIPLE_SPACE_CUH

#include "three_opt_common.cuh"

/** Key of "nothing elected yet" in an `atomicMin` election: larger than every delta key and every `rank_case`. */
#define ROUTE_KEY_NONE 0xFFFFFFFFFFFFFFFFull

/** Cases per triple in the rank (`1..7` fit in 3 bits). */
#define ROUTE_CASES_PER_TRIPLE 8

/** `C(m, 3)`; `0` for `m < 3` (the product vanishes for `m` in `0..2`). */
static __device__ __forceinline__ long long route_choose3(long long m)
{
    return m * (m - 1) * (m - 2) / 6;
}

/** Number of cut triples of a route with `K` customers. */
static __device__ __forceinline__ long long route_triple_count(int K)
{
    return route_choose3((long long)K + 1);
}

/** Triples whose first cut is smaller than `i`: `C(K + 1, 3) - C(K + 1 - i, 3)` (hockey-stick identity). */
static __device__ __forceinline__ long long route_first_cut_offset(int K, int i)
{
    return route_choose3((long long)K + 1) - route_choose3((long long)K + 1 - i);
}

/** Pairs `(j, k)` that precede cut `j' = j - i` among the `m = K - i` elements after `i`. */
static __device__ __forceinline__ long long route_pair_offset(long long m, long long jp)
{
    return (jp - 1) * m - (jp - 1) * jp / 2;
}

/** Position of the triple `(i, j, k)` in the lexicographic order of the route's triples. */
static __device__ __forceinline__ long long route_triple_rank(int K, int i, int j, int k)
{
    const long long m = K - i;
    const long long jp = j - i;
    return route_first_cut_offset(K, i) + route_pair_offset(m, jp) + (long long)(k - j - 1);
}

/** Inverse of `route_triple_rank`: two binary searches, `O(log K)`, run once per contiguous slice. */
static __device__ __forceinline__ void route_triple_unrank(int K, long long q, int &i, int &j, int &k)
{
    int lo = 0;
    int hi = K - 2;
    while (lo < hi)
    {
        const int mid = (lo + hi + 1) >> 1;
        if (route_first_cut_offset(K, mid) <= q)
        {
            lo = mid;
        }
        else
        {
            hi = mid - 1;
        }
    }
    i = lo;
    const long long rest = q - route_first_cut_offset(K, i);
    const long long m = K - i;
    int jl = 1;
    int jh = (int)m - 1;
    while (jl < jh)
    {
        const int mid = (jl + jh + 1) >> 1;
        if (route_pair_offset(m, mid) <= rest)
        {
            jl = mid;
        }
        else
        {
            jh = mid - 1;
        }
    }
    j = i + jl;
    k = j + 1 + (int)(rest - route_pair_offset(m, jl));
}

/** Order-preserving unsigned image of a signed delta (flip the sign bit). */
static __device__ __forceinline__ unsigned int route_bias_delta(int delta)
{
    return (unsigned int)delta ^ 0x80000000u;
}

/**
 * Stage-1 election key of a block-cooperative route: the biased delta alone, so `atomicMin` elects the steepest delta
 * whatever the route length. The rank is never packed next to it (see `route_slot_rank_case`).
 */
static __device__ __forceinline__ unsigned long long route_min_delta_key(int delta)
{
    return (unsigned long long)route_bias_delta(delta);
}

/** Delta of a key built by `route_min_delta_key`. */
static __device__ __forceinline__ int route_min_delta_of(unsigned long long key)
{
    return (int)((unsigned int)key ^ 0x80000000u);
}

/** Triple rank of the thread's best slot (`s.move_case[tid] != 0`) in a route of `K` customers. */
static __device__ __forceinline__ long long route_slot_rank(ThreeOptSlots s, int tid, int K)
{
    const int move_case = s.move_case[tid];
    const int j = s.j[tid];
    // Case 1 is stored with `k == j`; it ranks with the triple `(i, j, j + 1)`.
    const int k = (move_case == 1) ? (j + 1) : s.k[tid];
    return route_triple_rank(K, s.i[tid], j, k);
}

/**
 * Stage-2 election key of the thread's best slot: `8 * rank + case`, the position a sequential lexicographic scan
 * `(i, j, k, case)` reaches the move at. It is a full 64-bit value, so the route length is bounded by the scan time
 * (`O(K^3)`), never by the key width.
 */
static __device__ __forceinline__ unsigned long long route_slot_rank_case(ThreeOptSlots s, int tid, int K)
{
    return (unsigned long long)route_slot_rank(s, tid, K) * ROUTE_CASES_PER_TRIPLE +
           (unsigned long long)s.move_case[tid];
}

/** Reset a thread's slot to "no move" (`delta == 0`, so only a strictly improving move is recorded). */
static __device__ __forceinline__ void route_slot_reset(ThreeOptSlots s, int tid)
{
    s.delta[tid] = 0;
    s.i[tid] = -1;
    s.j[tid] = -1;
    s.k[tid] = -1;
    s.move_case[tid] = 0;
}

/**
 * Price the triples `q_lo <= rank < q_hi` of one route and keep the first minimum in `s[tid]`.
 *
 * `tour` / `edge` are the route's `n`-entry sequence and edge costs (`three_opt_scan_neighborhood` layout, `edge[n - 1]
 * == 0` for an open route); the walk follows the rank order, so the per-anchor values `(a, b, d_ab)` are loaded once
 * per `i` and the per-pair values once per `(i, j)`. Case 1 is priced when the walk enters a pair at `k == j + 1`, the
 * slot it is ranked with.
 */
static __device__ __forceinline__ void route_scan_range(
    const ThreeOptDist &dist, const int *tour, const int *edge, int n, int K, bool closed, long long q_lo,
    long long q_hi, ThreeOptSlots s, int tid)
{
    if (q_lo >= q_hi)
    {
        return;
    }
    int i = 0;
    int j = 1;
    int k = 2;
    if (q_lo > 0)
    {
        route_triple_unrank(K, q_lo, i, j, k);
    }
    long long remaining = q_hi - q_lo;
    int i_loaded = -1;
    int a = 0;
    int b = 0;
    int d_ab = 0;
    while (remaining > 0)
    {
        if (i != i_loaded)
        {
            a = tour[i];
            b = tour[i + 1];
            d_ab = edge[i];
            i_loaded = i;
        }
        const int c = tour[j];
        const int d = tour[j + 1];
        const int d_cd = edge[j];
        if (k == j + 1 && j > i + 1)
        {
            three_opt_eval_two_opt_pair(dist, s, tid, i, j, false, a, b, c, d, d_ab, d_cd, 0);
        }
        const long long room = (long long)(K - k) + 1;
        const int k_last = (remaining < room) ? (k + (int)remaining - 1) : K;
        three_opt_eval_k_range(
            dist, tour, edge, n, closed, s, tid, i, j, k, k_last, false, a, b, c, d, d_ab, d_cd, d_ab + d_cd, 0,
            nullptr);
        remaining -= (long long)(k_last - k) + 1;
        k = k_last + 1;
        if (k > K)
        {
            ++j;
            if (j > K - 1)
            {
                ++i;
                j = i + 1;
            }
            k = j + 1;
        }
    }
}

/** Reverse `tour[lo .. hi]` in place, serially (one thread owns the route). */
static __device__ __forceinline__ void route_reverse_serial(int *tour, int lo, int hi)
{
    while (lo < hi)
    {
        const int t = tour[lo];
        tour[lo] = tour[hi];
        tour[hi] = t;
        ++lo;
        --hi;
    }
}

/** Steps of reconnection `move_case` (`three_opt_apply_reconnection`): bit 0 reverses `S1`, bit 1 `S2`, bit 2 `S1 S2`. */
static __device__ __forceinline__ int route_case_steps(int move_case)
{
    const int s1 = (move_case == 1 || move_case == 4 || move_case == 5 || move_case == 7) ? 1 : 0;
    const int s2 = (move_case == 2 || move_case == 4 || move_case == 5 || move_case == 6) ? 2 : 0;
    const int all = (move_case == 3 || move_case == 5 || move_case == 6 || move_case == 7) ? 4 : 0;
    return s1 | s2 | all;
}

/**
 * Apply reconnection `move_case` at the cuts `(i, j, k)` to the route `tour` and refresh the edge costs it changed.
 * One thread owns the route: the reversals are serial (`O(m)`), which is negligible against the `O(m^3)` scan of the
 * pass. `edge[i .. k]` is recomputed; an open route keeps its virtual closing edge `edge[n - 1] == 0`.
 */
static __device__ __forceinline__ void route_apply_serial(
    const ThreeOptDist &dist, int *tour, int *edge, int n, bool closed, int i, int j, int k, int move_case)
{
    const int steps = route_case_steps(move_case);
    if (steps & 1)
    {
        route_reverse_serial(tour, i + 1, j);
    }
    if (steps & 2)
    {
        route_reverse_serial(tour, j + 1, k);
    }
    if (steps & 4)
    {
        route_reverse_serial(tour, i + 1, k);
    }
    const int hi = (!closed && k == n - 1) ? (k - 1) : k;
    for (int p = i; p <= hi; ++p)
    {
        edge[p] = dist(tour[p], tour[p + 1]);
    }
}

#endif // GPU_THREE_OPT_ROUTE_TRIPLE_SPACE_CUH
