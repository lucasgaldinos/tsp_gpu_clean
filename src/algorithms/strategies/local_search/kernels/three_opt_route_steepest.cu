/**
 * GPU VRP intra-route 3-opt kernel: one warp per route, steepest move per route and pass (`Task 18.6`, `DP18-3`).
 *
 * One block per individual of `(batch_size, width)`. The block finds the route boundaries once
 * (`intra_route_three_opt.cuh::route_table_build`), then each warp takes the next route from a block-level queue and
 * refines it alone: the route's cut triples are split in equal contiguous chunks over the 32 lanes, the steepest move is
 * elected by a `__shfl_xor_sync` butterfly on the `(delta, lexicographic rank, case)` tuple, and the reversal is
 * separated by `__syncwarp`. The move set is the 3-opt neighborhood of each route alone, so no capacity, fleet or
 * inter-route state exists.
 *
 * Compile with `-DTHREE_OPT_OPEN_PATH=0` for closed routes (`CVRP`, `DCVRP`) or `-DTHREE_OPT_OPEN_PATH=1` for open
 * routes (`OVRP`, no return edge); the host picks the specialisation from `constraints.return_to_depot`.
 * `-DTHREE_OPT_ROUTE_BLOCK_PHASE=1` adds the block-cooperative stage for the routes above `warp_max_customers`
 * (`hybrid_threshold` on the host) and `-DTHREE_OPT_ROUTE_CANDIDATES=1` the candidate-list scan; both are fixed per
 * strategy instance, so a specialisation never carries code it cannot reach.
 *
 * Launch with a block size that is a multiple of 32 and `6 * block_size` ints of dynamic shared memory (the five
 * three_opt_slots arrays and one chunk counter per thread).
 */

#include "intra_route_three_opt.cuh"

extern "C" __global__ void three_opt_route_steepest_kernel(
    int *__restrict__ routes,           // [batch_size, width] 0-delimited routes, refined in place
    const int *__restrict__ distances,  // [dist_stride, dist_stride], or nullptr for coordinate mode
    const double *__restrict__ coords,  // [dist_stride, 2|3], ignored when distances != nullptr
    const int *__restrict__ candidates, // [dist_stride, cand_k] sorted k-NN table, or nullptr
    const int width,
    const int dist_stride,
    const int batch_size,
    const int edge_type_code,
    const int cand_k,                   // 0 = exhaustive scan
    const int max_iterations,
    const int has_max_distance,
    const double max_route_distance,
    const double omega_l,
    const int warp_max_customers,       // routes up to this size go to a warp; INT_MAX without a block phase
    int *__restrict__ ws_int,                  // [batch_size, ws_int_stride] route table + route sequences (+ `pos`)
    unsigned long long *__restrict__ ws_key,   // [batch_size, ws_key_stride] election keys, route distances, prefix
    const long long ws_int_stride,
    const long long ws_key_stride
)
{
    const int ind_idx = blockIdx.x;
    if (ind_idx >= batch_size)
    {
        return;
    }
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    extern __shared__ int shared_mem[];

    const ThreeOptDist dist = {distances, coords, dist_stride, edge_type_code, distances != nullptr};
    const ThreeOptSlots slots = three_opt_slots(shared_mem, block_size);
    int *s_chunk_base = shared_mem + 5 * block_size;

    const RouteTable table = route_table_make(
        ws_int + (size_t)ind_idx * (size_t)ws_int_stride, ws_key + (size_t)ind_idx * (size_t)ws_key_stride, width);

    intra_route_three_opt_row(
        routes + (size_t)ind_idx * (size_t)width, width, dist, candidates, cand_k, table, slots, s_chunk_base,
        has_max_distance != 0, max_route_distance, omega_l, max_iterations, warp_max_customers, tid, block_size);
}
