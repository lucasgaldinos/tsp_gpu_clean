/**
 * GPU 3-opt multi-move kernel: greedy disjoint moves per pass (`DP18-2`).
 *
 * Mirrors `two_opt_multi_move.cu` (Rocki & Suda, 2013):
 *   1. One CUDA block refines one tour; each thread keeps its own steepest candidate.
 *   2. Each round a warp-shuffle argmin elects the steepest remaining candidate and the
 *      whole block applies it in place. No thread loops serially over the block.
 *   3. Every surviving candidate whose cut span `[i_t, k_t]` overlaps `[mi, mk]` is
 *      invalidated in parallel. Two moves are independent iff `k_t < mi || mk < i_t`:
 *      `tour[0]` is invariant and neither move touches the other's six cut endpoints.
 *   4. At most `min(block_size, n / 2)` moves are applied per pass.
 */

#include "three_opt_common.cuh"

extern "C" __global__ void three_opt_multi_move_batch_kernel(
    int *__restrict__ population,       // [population_size, n]
    const int *__restrict__ distances,  // [dist_stride, dist_stride], or nullptr for coordinate mode
    const double *__restrict__ coords,  // row-major coordinates (ignored when distances != nullptr)
    const int n,                        // stops per tour
    const int dist_stride,              // distance matrix row stride / problem dimension
    const int population_size,          // tours in the batch
    const int edge_type_code,           // GpuEdgeTypeCode for coordinate mode
    const int has_depot_endpoints_flag, // 0 = open cyclic tour, 1 = depot-bounded route
    const int use_shared_tour,          // 1 = cache tour and edge costs in shared memory
    const int *__restrict__ candidates, // [dist_stride, cand_k] sorted k-NN table, or nullptr
    const int cand_k,                   // 0 = exhaustive scan, else neighbors per node
    const int inner_k,                  // inner-loop width in [1, cand_k] for 3-opt probes
    int *__restrict__ positions,        // [population_size, n] inverse-map scratch (candidate mode)
    int *__restrict__ edge_costs_global // [population_size, n] edge-cost scratch (global-tour mode)
)
{
    const int route_id = blockIdx.x;
    if (route_id >= population_size)
        return;

    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    extern __shared__ int shared_mem[];

    const bool shmem_tour = use_shared_tour != 0;
    const bool has_depot_endpoints = has_depot_endpoints_flag != 0;
    const bool use_candidates =
        THREE_OPT_CANDIDATES_ALLOWED && !has_depot_endpoints && candidates != nullptr && cand_k > 0 && positions != nullptr;
    const ThreeOptDist dist = {distances, coords, dist_stride, edge_type_code, distances != nullptr};

    ThreeOptSlots slots = three_opt_slots(shared_mem, block_size);
    int *tour_global = population + (size_t)route_id * (size_t)n;
    int *tour_buf = shmem_tour ? (shared_mem + 5 * block_size) : tour_global;
    int *edge_buf = shmem_tour ? (tour_buf + n) : (edge_costs_global + (size_t)route_id * (size_t)n);
    // Candidate mode: inverse tour map; directed build (`DP18-9`): the per-route `G` buffer.
    int *pos = THREE_OPT_POS_BUFFER(use_candidates, positions, (size_t)route_id * (size_t)n);

    if (shmem_tour)
    {
        for (int idx = tid; idx < n; idx += block_size)
            tour_buf[idx] = tour_global[idx];
        __syncthreads();
    }

    three_opt_scan_neighborhood(
        dist, tour_buf, edge_buf, n, has_depot_endpoints, use_candidates, candidates, cand_k, inner_k, pos,
        slots, tid, block_size);

    const int max_moves = block_size < (n / 2) ? block_size : (n / 2);
    for (int applied = 0; applied < max_moves; ++applied)
    {
        int best_delta;
        const int winner = three_opt_elect_best(slots, tid, &best_delta);
        if (best_delta >= 0)
            break; // uniform across the block: every thread read the same broadcast value

        const int mi = slots.i[winner];
        const int mj = slots.j[winner];
        const int mk = slots.k[winner];
        const int move_case = slots.move_case[winner];
        three_opt_apply_reconnection(tour_global, tour_buf, shmem_tour, mi, mj, mk, move_case, tid, block_size);

        // The winner overlaps itself, so it is retired here along with every conflicting rival.
        if (slots.delta[tid] < 0 && !(slots.k[tid] < mi || mk < slots.i[tid]))
        {
            slots.delta[tid] = 0;
        }
        __syncthreads();
    }

    if (shmem_tour)
    {
        for (int idx = tid; idx < n; idx += block_size)
            tour_global[idx] = tour_buf[idx];
    }
}
