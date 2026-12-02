/**
 * GPU 3-opt single-tour kernel: the per-route `CPU -> GPU -> CPU` baseline (`DP18-2`).
 *
 * Mirrors `two_opt_single.cu`: one block, one tour per launch, the same scan, election
 * and reconnection primitives as `three_opt_batch.cu`. It always reads the dense distance
 * matrix, like the 2-opt baseline, and exists to measure transfer-bound execution.
 */

#include "three_opt_common.cuh"

extern "C" __global__ void three_opt_kernel(
    int *__restrict__ tour,             // [n] single tour
    const int *__restrict__ distances,  // [dist_stride, dist_stride]
    const int n,                        // stops in the tour
    const int dist_stride,              // distance matrix row stride / problem dimension
    const int has_depot_endpoints_flag, // 0 = open cyclic tour, 1 = depot-bounded route
    const int use_shared_tour,          // 1 = cache tour and edge costs in shared memory
    const int *__restrict__ candidates, // [dist_stride, cand_k] sorted k-NN table, or nullptr
    const int cand_k,                   // 0 = exhaustive scan, else neighbors per node
    const int inner_k,                  // inner-loop width in [1, cand_k]
    int *__restrict__ positions,        // [n] inverse-map scratch (candidate mode)
    int *__restrict__ edge_costs_global // [n] edge-cost scratch (global-tour mode)
)
{
    if (blockIdx.x != 0)
        return;

    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    extern __shared__ int shared_mem[];

    const bool shmem_tour = use_shared_tour != 0;
    const bool has_depot_endpoints = has_depot_endpoints_flag != 0;
    const bool use_candidates =
        THREE_OPT_CANDIDATES_ALLOWED && !has_depot_endpoints && candidates != nullptr && cand_k > 0 && positions != nullptr;
    const ThreeOptDist dist = {distances, nullptr, dist_stride, 0, true};

    ThreeOptSlots slots = three_opt_slots(shared_mem, block_size);
    int *tour_buf = shmem_tour ? (shared_mem + 5 * block_size) : tour;
    int *edge_buf = shmem_tour ? (tour_buf + n) : edge_costs_global;

    if (shmem_tour)
    {
        for (int idx = tid; idx < n; idx += block_size)
            tour_buf[idx] = tour[idx];
        __syncthreads();
    }

    three_opt_scan_neighborhood(
        dist, tour_buf, edge_buf, n, has_depot_endpoints, use_candidates, candidates, cand_k, inner_k, positions,
        slots, tid, block_size);

    int best_delta;
    const int winner = three_opt_elect_best(slots, tid, &best_delta);
    if (best_delta < 0)
    {
        three_opt_apply_reconnection(
            tour, tour_buf, shmem_tour, slots.i[winner], slots.j[winner], slots.k[winner],
            slots.move_case[winner], tid, block_size);
    }

    if (shmem_tour)
    {
        for (int idx = tid; idx < n; idx += block_size)
            tour[idx] = tour_buf[idx];
    }
}
