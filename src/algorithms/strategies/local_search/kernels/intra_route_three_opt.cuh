/**
 * Intra-route `3-opt` refinement of `0`-delimited VRP rows (`Task 18.6`, `DP18-3`).
 *
 * One CUDA block owns one row (individual) and refines ALL its routes. The routes are small (a dozen customers) but
 * numerous, and a pass over one route is a `O(m^3)` scan:
 *
 *   1. `route_table_build`: the run boundaries of the row come from one block-wide count/scan over the row (not two
 *      block reductions per route); every route is copied once into its own `[0, c_1, ..., c_s, 0]` (closed,
 *      `THREE_OPT_OPEN_PATH == 0`, `CVRP`/`DCVRP`) or `[0, c_1, ..., c_s]` (open, `THREE_OPT_OPEN_PATH == 1`, `OVRP`,
 *      virtual closing edge of cost 0, `analysis-3opt.md` section 8.3) sequence with its edge costs.
 *   2. `warp_route_queue`: one warp owns a route end to end. The route's triples (`three_opt_route_triple_space.cuh`)
 *      are split in equal contiguous chunks over the 32 lanes, the steepest move is elected with `__shfl_xor_sync` on
 *      the `(delta, lexicographic rank, case)` tuple and applied with `__syncwarp`. A warp whose route converged takes
 *      the next one from a block-level queue, so a short route never waits for the longest one of the row, and no
 *      `__syncthreads` is reachable from the per-warp code.
 *   3. Optional (`THREE_OPT_ROUTE_BLOCK_PHASE`), `route_segmented_passes`: the routes longer than `hybrid_threshold`
 *      are refined by the whole block. Per pass their triple spaces are concatenated by one prefix sum and cut into
 *      `block_size` equal contiguous chunks; a chunk crosses route boundaries. The move is elected in two `atomicMin`
 *      stages per route (steepest delta, then the smallest 64-bit rank among the moves of that delta), and every route
 *      applies its own steepest move in the same pass. A route with no improving (or no accepted) move leaves the index
 *      space for good, and the number of block barriers per pass is constant.
 *   4. `route_table_write_back`: the customers return to their row slots; every `0` of the row never moves, so the
 *      customer set, the load and the delimiter positions of every route are invariant and no capacity check exists.
 *
 * Neither election packs the delta and the rank into one word, so no route length or instance size is rejected; the
 * scan time `O(K^3)` per route is the only bound.
 *
 * The per-triple delta arithmetic is `three_opt_eval_k_range` of `three_opt_common.cuh`, the code of the tour kernels.
 *
 * `max_route_distance` / `omega_l` gate the accepted move with the arithmetic of `intra_route_penalized_delta`
 * (host) and of `vrp_ls_intra_two_opt_route`: `pen = delta + omega_l * (excess_after - excess_before)`, accepted when
 * `delta < 0` and `pen < CVRP_DELTA_EPS`. The move is the steepest on the raw delta, which orders moves like `pen` for any
 * finite `omega_l >= 0`. The route distance is read once (`route_table_build`) and then follows the accepted deltas,
 * which are exact `int` differences, so it equals the sum of the edges at every pass.
 *
 * `candidate_k` (closed routes only): the pruned scan of the tour kernels keeps its anchor-strided shape, one route
 * at a time with the whole block (`route_candidate_passes`); `pos` maps node -> position for the customers of the route
 * being refined and `-1` for every other node, the one-route-at-a-time form of the `cust_route` / `cust_pos` map that
 * `vrp_ls_eval_customer` reads. Open routes always scan exhaustively.
 *
 * Block size: a multiple of 32 (`route_block_exclusive_scan` uses warp shuffles with a full mask).
 */

#ifndef GPU_INTRA_ROUTE_THREE_OPT_CUH
#define GPU_INTRA_ROUTE_THREE_OPT_CUH

// Must precede `three_opt_common.cuh`: the pruned scan reads `pos[v]` of nodes outside the route.
#ifndef THREE_OPT_SPARSE_POSITIONS
#define THREE_OPT_SPARSE_POSITIONS 1
#endif

#include "three_opt_common.cuh"
#include "three_opt_route_triple_space.cuh"
#include "vrp_route_prefix_buffers.cuh"

#if THREE_OPT_OPEN_PATH > 1
#error "intra-route 3-opt supports THREE_OPT_OPEN_PATH 0 (closed routes) and 1 (open routes, fixed start) only"
#endif

/** `1`: routes above `warp_max_customers` are refined by the whole block (`LocalSearchGPURouteThreeOpt(hybrid_threshold=...)`). */
#ifndef THREE_OPT_ROUTE_BLOCK_PHASE
#define THREE_OPT_ROUTE_BLOCK_PHASE 0
#endif

/** `1`: the kernel also carries the anchor-strided candidate-list scan (`candidate_k`); `0` drops it from the binary. */
#ifndef THREE_OPT_ROUTE_CANDIDATES
#define THREE_OPT_ROUTE_CANDIDATES 0
#endif

/** Routes are refined only from two customers on; a one-customer route has no reconnection. */
#define INTRA_ROUTE_MIN_CUSTOMERS 2

/**
 * Per-individual view of the route workspace. A route `r` occupies `tour[off .. off + n)` and `edge[off .. off + n)`
 * with `off = start[r] + 2 * r`: blocks never overlap (`start[r + 1] >= start[r] + len[r] + 1`) and the layout needs no
 * prefix sum.
 */
struct RouteTable
{
    int *start;               // [runs] row index of the first customer of route r
    int *len;                 // [runs] customers of route r (the row index of the last one on entry to `route_table_build`)
    int *state;               // [runs] 1 while route r is still improving
    int *tour;                // route sequences, `off(r)` based
    int *edge;                // edge costs of the route sequences
    int *pos;                 // [dist_stride] node -> position, candidate mode only
    unsigned long long *best; // [runs] stage-1 election key of the pass (steepest delta)
    unsigned long long *rank; // [runs] stage-2 election key of the pass (`8 * rank + case` among the steepest)
    unsigned long long *cur;  // [runs] route distance
    unsigned long long *pre;  // [runs + 1] exclusive prefix of the triple counts
};

/** Upper bound on maximal runs of non-zero entries in a row of `width` entries (each needs a separator). */
static __device__ __forceinline__ int route_table_run_cap(int width)
{
    return (width + 1) / 2;
}

/** Carve the per-individual workspaces (`ws_int` ints, `ws_key` 64-bit words) of a row of `width` entries. */
static __device__ __forceinline__ RouteTable route_table_make(int *ws_int, unsigned long long *ws_key, int width)
{
    const int r_cap = route_table_run_cap(width);
    const int l_cap = width + 2 * r_cap + 2;
    RouteTable t;
    t.start = ws_int;
    t.len = t.start + r_cap;
    t.state = t.len + r_cap;
    t.tour = t.state + r_cap;
    t.edge = t.tour + l_cap;
    t.pos = t.edge + l_cap;
    t.best = ws_key;
    t.rank = t.best + r_cap;
    t.cur = t.rank + r_cap;
    t.pre = t.cur + r_cap;
    return t;
}

/**
 * Exclusive prefix sum of one 64-bit value per thread; `*total` receives the block sum on every thread. Ends with a
 * barrier, so `s_part` can be reused immediately.
 */
static __device__ __forceinline__ unsigned long long route_block_exclusive_scan(
    unsigned long long v, unsigned long long *s_part, unsigned long long *total, int tid, int block_size)
{
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = block_size >> 5;
    unsigned long long x = v;
    for (int off = 1; off < 32; off <<= 1)
    {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off)
        {
            x += y;
        }
    }
    if (lane == 31)
    {
        s_part[warp] = x;
    }
    __syncthreads();
    unsigned long long base = 0;
    unsigned long long sum = 0;
    for (int w = 0; w < n_warps; ++w)
    {
        const unsigned long long p = s_part[w];
        if (w < warp)
        {
            base += p;
        }
        sum += p;
    }
    *total = sum;
    __syncthreads();
    return base + x - v;
}

/**
 * Find every route of `row`, copy it into the workspace and price its edges. Returns the number of runs on every
 * thread and ends with a barrier. `s_chunk_base[tid]` keeps the runs started before this thread's slice of the row,
 * which `route_table_write_back` reuses.
 *
 * The boundaries are one count over equal row slices plus one scan: a run starts at `row[p] != 0` after a `0` and ends
 * at `row[p] != 0` before a `0`, the `k`-th start pairing with the `k`-th end. Routes of one customer stay in the table
 * with `state == 0` so the write-back is the identity for them.
 */
static __device__ __forceinline__ int route_table_build(
    const int *row, int width, const ThreeOptDist &dist, bool closed, bool has_dist, RouteTable t, int *s_chunk_base,
    int tid, int block_size)
{
    __shared__ unsigned long long s_part[32];
    const int per = (width + block_size - 1) / block_size;
    const int p0 = min(tid * per, width);
    const int p1 = min(p0 + per, width);

    unsigned long long starts = 0;
    unsigned long long ends = 0;
    for (int p = p0; p < p1; ++p)
    {
        if (row[p] != 0)
        {
            starts += (p == 0 || row[p - 1] == 0) ? 1u : 0u;
            ends += (p + 1 == width || row[p + 1] == 0) ? 1u : 0u;
        }
    }
    unsigned long long total;
    const unsigned long long ex = route_block_exclusive_scan(starts | (ends << 32), s_part, &total, tid, block_size);
    int start_idx = (int)(ex & 0xFFFFFFFFull);
    int end_idx = (int)(ex >> 32);
    s_chunk_base[tid] = start_idx;
    const int runs = (int)(total & 0xFFFFFFFFull);

    for (int p = p0; p < p1; ++p)
    {
        if (row[p] != 0)
        {
            if (p == 0 || row[p - 1] == 0)
            {
                t.start[start_idx++] = p;
            }
            if (p + 1 == width || row[p + 1] == 0)
            {
                t.len[end_idx++] = p; // last index for now, turned into the length below
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < runs; r += block_size)
    {
        const int st = t.start[r];
        const int s = t.len[r] - st + 1;
        const int off = st + 2 * r;
        t.len[r] = s;
        t.tour[off] = 0;
        if (closed)
        {
            t.tour[off + s + 1] = 0;
            const int closing = dist(row[st + s - 1], 0);
            t.edge[off + s] = closing;
            t.cur[r] = (unsigned long long)closing;
        }
        else
        {
            t.edge[off + s] = 0; // virtual closing edge of the open path
            t.cur[r] = 0ull;
        }
    }
    __syncthreads();

    int run = s_chunk_base[tid] - 1; // the run in progress at the start of this slice, if the slice starts mid-run
    unsigned long long part = 0;
    int st = 0;
    bool cached = false;
    for (int p = p0; p < p1; ++p)
    {
        const int v = row[p];
        if (v == 0)
        {
            continue;
        }
        const bool is_start = (p == 0) || (row[p - 1] == 0);
        if (is_start)
        {
            if (has_dist && part != 0ull && run >= 0)
            {
                atomicAdd(t.cur + run, part);
            }
            part = 0ull;
            ++run;
            cached = false;
        }
        if (!cached)
        {
            st = t.start[run];
            cached = true;
        }
        const int off = st + 2 * run;
        const int e = dist(is_start ? 0 : row[p - 1], v);
        t.tour[off + (p - st) + 1] = v;
        t.edge[off + (p - st)] = e;
        part += (unsigned long long)e;
    }
    if (has_dist && part != 0ull && run >= 0)
    {
        atomicAdd(t.cur + run, part);
    }
    __syncthreads();
    return runs;
}

/** Copy the refined routes back to their row slots (the `0` entries are never touched). Needs a barrier before. */
static __device__ __forceinline__ void route_table_write_back(
    int *row, int width, RouteTable t, const int *s_chunk_base, int tid, int block_size)
{
    const int per = (width + block_size - 1) / block_size;
    const int p0 = min(tid * per, width);
    const int p1 = min(p0 + per, width);
    int run = s_chunk_base[tid] - 1;
    int st = 0;
    bool cached = false;
    for (int p = p0; p < p1; ++p)
    {
        if (row[p] == 0)
        {
            continue;
        }
        if (p == 0 || row[p - 1] == 0)
        {
            ++run;
            cached = false;
        }
        if (!cached)
        {
            st = t.start[run];
            cached = true;
        }
        row[p] = t.tour[st + 2 * run + (p - st) + 1];
    }
}

/**
 * Acceptance of a steepest move of raw delta `best_delta` on a route of distance `cur`: improving, and with
 * `max_route_distance` also a negative penalized delta (`intra_route_penalized_delta`).
 */
static __device__ __forceinline__ bool route_accept_move(
    int best_delta, long long cur, bool has_dist, double max_route_distance, double omega_l)
{
    if (!(best_delta < 0))
    {
        return false;
    }
    if (!has_dist)
    {
        return true;
    }
    const long long new_dist = cur + (long long)best_delta;
    const double old_v = ((double)cur > max_route_distance) ? ((double)cur - max_route_distance) : 0.0;
    const double new_v = ((double)new_dist > max_route_distance) ? ((double)new_dist - max_route_distance) : 0.0;
    const double old_p = (old_v > 0.0) ? (omega_l * old_v) : 0.0;
    const double new_p = (new_v > 0.0) ? (omega_l * new_v) : 0.0;
    const double pen_delta = (double)best_delta + (new_p - old_p);
    return pen_delta < CVRP_DELTA_EPS;
}

/**
 * Scan the slice `[lo, hi)` of the concatenated triple spaces (it may start and end inside different routes) and fold
 * every route segment into that route's election key. The move is elected in two stages because a delta and a
 * lexicographic rank cannot share one 64-bit word without bounding the route length:
 *
 *   - `kRankStage == false`: each thread keeps its first minimum of the segment and `atomicMin`s its delta into
 *     `t.best[r]`;
 *   - `kRankStage == true`: after the barrier every thread re-scans the same segment with the slot threshold set to
 *     `min_delta + 1`, so its first improving-or-equal move is a steepest one, and `atomicMin`s `8 * rank + case` into
 *     `t.rank[r]`. The minimum over all threads is the steepest move the sequential scan meets first, independent of
 *     thread timing and of where the chunk boundaries fall.
 */
template <bool kRankStage>
static __device__ __forceinline__ void route_scan_chunk(
    const ThreeOptDist &dist, RouteTable t, int runs, bool closed, unsigned long long lo, unsigned long long hi,
    ThreeOptSlots slots, int tid)
{
    unsigned long long idx = lo;
    if (idx >= hi)
    {
        return;
    }
    int rl = 0;
    int rh = runs - 1;
    while (rl < rh)
    {
        const int mid = (rl + rh + 1) >> 1;
        if (t.pre[mid] <= idx)
        {
            rl = mid;
        }
        else
        {
            rh = mid - 1;
        }
    }
    int r = rl;
    while (idx < hi)
    {
        while (t.pre[r + 1] <= idx)
        {
            ++r; // routes that left the index space have an empty slice
        }
        const unsigned long long seg_end = (hi < t.pre[r + 1]) ? hi : t.pre[r + 1];
        const int K = t.len[r];
        const int off = t.start[r] + 2 * r;
        route_slot_reset(slots, tid);
        bool scan = true;
        if constexpr (kRankStage)
        {
            const unsigned long long best = t.best[r];
            scan = (best != ROUTE_KEY_NONE);
            if (scan)
            {
                slots.delta[tid] = route_min_delta_of(best) + 1; // strict `<` then admits only deltas equal to the minimum
            }
        }
        if (scan)
        {
            route_scan_range(
                dist, t.tour + off, t.edge + off, closed ? (K + 2) : (K + 1), K, closed,
                (long long)(idx - t.pre[r]), (long long)(seg_end - t.pre[r]), slots, tid);
            if constexpr (kRankStage)
            {
                if (slots.move_case[tid] != 0)
                {
                    atomicMin(t.rank + r, route_slot_rank_case(slots, tid, K));
                }
            }
            else
            {
                if (slots.delta[tid] < 0)
                {
                    atomicMin(t.best + r, route_min_delta_key(slots.delta[tid]));
                }
            }
            route_slot_reset(slots, tid);
        }
        idx = seg_end;
        ++r;
    }
}

/**
 * Refine the routes with at least `min_customers` customers: up to `max_iterations` passes, each applying every
 * improving route's steepest move. Ends with a barrier. `t.state` of the other routes stays `0`, so a kernel can hand
 * only its large routes to this pass after another stage refined the small ones.
 */
static __device__ __forceinline__ void route_segmented_passes(
    const ThreeOptDist &dist, RouteTable t, int runs, bool closed, bool has_dist, double max_route_distance,
    double omega_l, int max_iterations, int min_customers, ThreeOptSlots slots, int tid, int block_size)
{
    __shared__ unsigned long long s_part[32];
    for (int r = tid; r < runs; r += block_size)
    {
        t.state[r] = (t.len[r] >= min_customers && t.len[r] >= INTRA_ROUTE_MIN_CUSTOMERS) ? 1 : 0;
        t.best[r] = ROUTE_KEY_NONE;
        t.rank[r] = ROUTE_KEY_NONE;
    }
    route_slot_reset(slots, tid);
    __syncthreads();

    const int per = (runs + block_size - 1) / block_size;
    const int r0 = min(tid * per, runs);
    const int r1 = min(r0 + per, runs);
    for (int it = 0; it < max_iterations; ++it)
    {
        // Triple spaces of the routes still in play, concatenated by an exclusive prefix sum.
        unsigned long long running = 0;
        for (int r = r0; r < r1; ++r)
        {
            t.pre[r] = running;
            running += t.state[r] ? (unsigned long long)route_triple_count(t.len[r]) : 0ull;
        }
        unsigned long long total;
        const unsigned long long base = route_block_exclusive_scan(running, s_part, &total, tid, block_size);
        for (int r = r0; r < r1; ++r)
        {
            t.pre[r] += base;
        }
        if (tid == 0)
        {
            t.pre[runs] = total;
        }
        __syncthreads();
        if (total == 0ull)
        {
            break;
        }

        // Equal contiguous chunk of the concatenated space; it may start and end inside different routes.
        const unsigned long long lo = total * (unsigned long long)tid / (unsigned long long)block_size;
        const unsigned long long hi = total * (unsigned long long)(tid + 1) / (unsigned long long)block_size;
        route_scan_chunk<false>(dist, t, runs, closed, lo, hi, slots, tid); // stage 1: steepest delta per route
        __syncthreads();
        route_scan_chunk<true>(dist, t, runs, closed, lo, hi, slots, tid); // stage 2: first steepest move per route
        __syncthreads();

        // Every route applies its own steepest move; a route with none (or a refused one) is done.
        for (int r = tid; r < runs; r += block_size)
        {
            if (!t.state[r])
            {
                continue;
            }
            const unsigned long long key = t.best[r];
            const unsigned long long rank_case = t.rank[r];
            if (key == ROUTE_KEY_NONE)
            {
                t.state[r] = 0;
                continue;
            }
            t.best[r] = ROUTE_KEY_NONE;
            t.rank[r] = ROUTE_KEY_NONE;
            const int delta = route_min_delta_of(key);
            if (!route_accept_move(delta, (long long)t.cur[r], has_dist, max_route_distance, omega_l))
            {
                t.state[r] = 0;
                continue;
            }
            const int move_case = (int)(rank_case & 7ull);
            const int K = t.len[r];
            int i, j, k;
            route_triple_unrank(K, (long long)(rank_case >> 3), i, j, k);
            const int off = t.start[r] + 2 * r;
            route_apply_serial(
                dist, t.tour + off, t.edge + off, closed ? (K + 2) : (K + 1), closed, i, j,
                (move_case == 1) ? j : k, move_case);
            t.cur[r] = (unsigned long long)((long long)t.cur[r] + (long long)delta);
        }
        __syncthreads();
    }
}

/**
 * Candidate-list scan of the closed route `tour[0 .. n)`: fills each thread's steepest candidate in `s[tid]` and ends
 * with a barrier. The anchors are the removed edges `(i, i + 1)`, `0 <= i <= n - 2`, strided over the block; `pos` holds the
 * route's customers at their positions and `-1` for every other node.
 */
static __device__ __forceinline__ void route_candidate_scan(
    const ThreeOptDist &dist, const int *tour, int *edge, int n, const int *candidates, int cand_k, int *pos,
    ThreeOptSlots s, int tid, int block_size)
{
    for (int idx = tid; idx < n - 1; idx += block_size)
    {
        edge[idx] = dist(tour[idx], tour[idx + 1]);
    }
    route_slot_reset(s, tid);
    for (int idx = 1 + tid; idx < n - 1; idx += block_size)
    {
        pos[tour[idx]] = idx;
    }
    __syncthreads();
    for (int i = tid; i <= n - 2; i += block_size)
    {
        three_opt_scan_candidates_at(dist, tour, edge, n, candidates, cand_k, cand_k, pos, s, tid, i);
    }
    __syncthreads();
}

/**
 * Refine the closed routes one after another with the whole block and the candidate-list scan (anchors strided over
 * the block, `three_opt_elect_best`, cooperative reversal). `pos` is `-1` everywhere on entry and on exit.
 */
static __device__ __forceinline__ void route_candidate_passes(
    const ThreeOptDist &dist, RouteTable t, int runs, bool has_dist, double max_route_distance, double omega_l,
    int max_iterations, const int *candidates, int cand_k, ThreeOptSlots slots, int tid, int block_size)
{
    for (int r = 0; r < runs; ++r)
    {
        const int s = t.len[r];
        if (s < INTRA_ROUTE_MIN_CUSTOMERS)
        {
            continue;
        }
        const int off = t.start[r] + 2 * r;
        int *tour = t.tour + off;
        int *edge = t.edge + off;
        const int n = s + 2;
        long long cur = (long long)t.cur[r];
        for (int it = 0; it < max_iterations; ++it)
        {
            route_candidate_scan(dist, tour, edge, n, candidates, cand_k, t.pos, slots, tid, block_size);
            int best_delta;
            const int winner = three_opt_elect_best(slots, tid, &best_delta);
            if (!route_accept_move(best_delta, cur, has_dist, max_route_distance, omega_l))
            {
                break;
            }
            three_opt_apply_reconnection(
                tour, tour, false, slots.i[winner], slots.j[winner], slots.k[winner], slots.move_case[winner], tid,
                block_size);
            cur += (long long)best_delta;
        }
        for (int idx = 1 + tid; idx <= s; idx += block_size)
        {
            t.pos[tour[idx]] = -1;
        }
        __syncthreads();
    }
}

/** Warp width the one-warp-per-route code is written for (`__shfl_xor_sync` butterfly, equal chunks per lane). */
#define ROUTE_WARP_SIZE 32

#define ROUTE_WARP_FULL_MASK 0xffffffffu

/** One elected move: the tuple the election minimises lexicographically, `move_case == 0` meaning "none". */
struct RouteMove
{
    int delta;
    long long rank;
    int move_case;
};

/** `a` precedes `b` in `(delta, rank, case)` order: the steepest move, then the one a sequential scan meets first. */
static __device__ __forceinline__ bool route_move_precedes(const RouteMove &a, const RouteMove &b)
{
    if (a.delta != b.delta)
    {
        return a.delta < b.delta;
    }
    if (a.rank != b.rank)
    {
        return a.rank < b.rank;
    }
    return a.move_case < b.move_case;
}

/**
 * Butterfly minimum of the `(delta, rank, case)` tuple over the 32 lanes: every lane returns the same move, with no
 * barrier and without packing the delta and the rank into one word (a lane without a move carries `delta == 0`, which
 * every improving delta precedes).
 */
static __device__ __forceinline__ RouteMove warp_elect_move(RouteMove move)
{
    for (int offset = ROUTE_WARP_SIZE / 2; offset > 0; offset >>= 1)
    {
        RouteMove other;
        other.delta = __shfl_xor_sync(ROUTE_WARP_FULL_MASK, move.delta, offset);
        other.rank = __shfl_xor_sync(ROUTE_WARP_FULL_MASK, move.rank, offset);
        other.move_case = __shfl_xor_sync(ROUTE_WARP_FULL_MASK, move.move_case, offset);
        if (route_move_precedes(other, move))
        {
            move = other;
        }
    }
    return move;
}

/** Reverse `tour[lo .. hi]` with the lanes of one warp (disjoint swaps; the caller separates reversals by `__syncwarp`). */
static __device__ __forceinline__ void warp_reverse(int *tour, int lo, int hi, int lane)
{
    const int pairs = (hi - lo + 1) >> 1;
    for (int p = lane; p < pairs; p += ROUTE_WARP_SIZE)
    {
        const int left = lo + p;
        const int right = hi - p;
        const int swap = tour[left];
        tour[left] = tour[right];
        tour[right] = swap;
    }
}

/**
 * Refine route `r` with one warp: the route's `C(K + 1, 3)` triples are cut into 32 equal contiguous chunks, one per
 * lane; the steepest move is elected by `warp_elect_move`; the reversals and the edge refresh are strided over the
 * lanes and separated by `__syncwarp`. Up to `max_iterations` moves, each gated by `route_accept_move`. Every decision
 * is warp-uniform because every lane holds the elected move, so no lane leaves the loop alone.
 */
static __device__ __forceinline__ void warp_refine_route(
    const ThreeOptDist &dist, RouteTable t, int r, bool closed, bool has_dist, double max_route_distance,
    double omega_l, int max_iterations, ThreeOptSlots slots, int tid)
{
    const int lane = tid & (ROUTE_WARP_SIZE - 1);
    const int K = t.len[r];
    const int off = t.start[r] + 2 * r;
    int *tour = t.tour + off;
    int *edge = t.edge + off;
    const int n = closed ? (K + 2) : (K + 1);
    const unsigned long long total = (unsigned long long)route_triple_count(K);
    const long long lo = (long long)(total * (unsigned long long)lane / ROUTE_WARP_SIZE);
    const long long hi = (long long)(total * (unsigned long long)(lane + 1) / ROUTE_WARP_SIZE);
    long long cur = (long long)t.cur[r];

    for (int it = 0; it < max_iterations; ++it)
    {
        route_slot_reset(slots, tid);
        route_scan_range(dist, tour, edge, n, K, closed, lo, hi, slots, tid);
        RouteMove move = {0, 0x7fffffffffffffffll, 0};
        if (slots.delta[tid] < 0)
        {
            move.delta = slots.delta[tid];
            move.rank = route_slot_rank(slots, tid, K);
            move.move_case = slots.move_case[tid];
        }
        move = warp_elect_move(move);
        if (move.move_case == 0 || !route_accept_move(move.delta, cur, has_dist, max_route_distance, omega_l))
        {
            break;
        }
        int i, j, k;
        route_triple_unrank(K, move.rank, i, j, k);
        if (move.move_case == 1)
        {
            k = j;
        }
        const int steps = route_case_steps(move.move_case);
        if (steps & 1)
        {
            warp_reverse(tour, i + 1, j, lane);
        }
        if (steps & 2)
        {
            warp_reverse(tour, j + 1, k, lane);
        }
        __syncwarp();
        if (steps & 4)
        {
            warp_reverse(tour, i + 1, k, lane);
            __syncwarp();
        }
        const int edge_hi = (!closed && k == n - 1) ? (k - 1) : k;
        for (int p = i + lane; p <= edge_hi; p += ROUTE_WARP_SIZE)
        {
            edge[p] = dist(tour[p], tour[p + 1]);
        }
        __syncwarp();
        cur += (long long)move.delta;
    }
}

/**
 * Drain the block queue: each warp takes the next route of `2 <= customers <= max_customers` and refines it. Routes
 * come from a shared counter (`atomicAdd` by lane 0, broadcast with `__shfl_sync`), so a warp whose route converged
 * after two passes takes the next one instead of waiting for the longest route of the row. No `__syncthreads` is
 * reachable from here: a warp may sit inside a long route while its siblings have run out of work, and a block barrier
 * in that state would deadlock. `s_next` must be `0` before the barriers of `route_table_build`.
 */
static __device__ __forceinline__ void warp_route_queue(
    const ThreeOptDist &dist, RouteTable t, int runs, bool closed, bool has_dist, double max_route_distance,
    double omega_l, int max_iterations, int max_customers, int *s_next, ThreeOptSlots slots, int tid)
{
    const int lane = tid & (ROUTE_WARP_SIZE - 1);
    while (true)
    {
        int r = 0;
        if (lane == 0)
        {
            r = atomicAdd(s_next, 1);
        }
        r = __shfl_sync(ROUTE_WARP_FULL_MASK, r, 0);
        if (r >= runs)
        {
            break;
        }
        const int customers = t.len[r];
        if (customers < INTRA_ROUTE_MIN_CUSTOMERS || customers > max_customers)
        {
            continue;
        }
        warp_refine_route(dist, t, r, closed, has_dist, max_route_distance, omega_l, max_iterations, slots, tid);
    }
}

/**
 * Refine every route of one `0`-delimited row in place. `s_chunk_base` has `block_size` ints of shared memory;
 * `t.pos` is only read in candidate mode, where it must hold `dist.stride` ints.
 *
 * Exhaustive scan: a warp takes each route of at most `warp_max_customers` customers (`warp_route_queue`; `0` skips
 * the stage). With `-DTHREE_OPT_ROUTE_BLOCK_PHASE=1` the routes above it are then refined by the whole block
 * (`route_segmented_passes`); without it every route is a warp route and `warp_max_customers` should be `INT_MAX`.
 * With `-DTHREE_OPT_ROUTE_CANDIDATES=1` and `candidate_k > 0`, closed routes use the anchor-strided candidate scan one
 * route at a time instead.
 */
static __device__ __forceinline__ void intra_route_three_opt_row(
    int *row, int width, const ThreeOptDist &dist, const int *candidates, int cand_k, RouteTable t, ThreeOptSlots slots,
    int *s_chunk_base, bool has_dist, double max_route_distance, double omega_l, int max_iterations,
    int warp_max_customers, int tid, int block_size)
{
    __shared__ int s_next;
    constexpr bool closed = (THREE_OPT_OPEN_PATH == 0);
    const bool use_candidates = (THREE_OPT_ROUTE_CANDIDATES != 0) && closed && candidates != nullptr && cand_k > 0;
    if (tid == 0)
    {
        s_next = 0;
    }
    if (use_candidates)
    {
        for (int k = tid; k < dist.stride; k += block_size)
        {
            t.pos[k] = -1;
        }
    }
    const int runs = route_table_build(row, width, dist, closed, has_dist, t, s_chunk_base, tid, block_size);
    if (use_candidates)
    {
        route_candidate_passes(
            dist, t, runs, has_dist, max_route_distance, omega_l, max_iterations, candidates, cand_k, slots, tid,
            block_size);
    }
    else
    {
        if (warp_max_customers > 0)
        {
            warp_route_queue(
                dist, t, runs, closed, has_dist, max_route_distance, omega_l, max_iterations, warp_max_customers,
                &s_next, slots, tid);
        }
        if constexpr (THREE_OPT_ROUTE_BLOCK_PHASE != 0)
        {
            const int block_min = (warp_max_customers == 0x7fffffff) ? warp_max_customers : (warp_max_customers + 1);
            route_segmented_passes(
                dist, t, runs, closed, has_dist, max_route_distance, omega_l, max_iterations, block_min, slots, tid,
                block_size);
        }
        __syncthreads();
    }
    route_table_write_back(row, width, t, s_chunk_base, tid, block_size);
}

#endif
