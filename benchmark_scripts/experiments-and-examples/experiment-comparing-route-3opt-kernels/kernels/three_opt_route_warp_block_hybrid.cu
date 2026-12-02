/**
 * Variant `C-hybrid` of the intra-route 3-opt experiment (`Task 18.6`): variant `C` (one warp per route) for the routes
 * of up to `hybrid_threshold` customers, then the whole block cooperatively for the larger ones.
 *
 * A route's scan is `O(m^3)`, so one warp serialises a long route that the block could split over all its threads. The
 * warps drain the queue of small routes (`warp_route_queue`, no block barrier inside); every thread then joins
 * `route_segmented_passes` of this folder's frozen `intra_route_three_opt.cuh`, restricted to the routes above the
 * threshold, whose triple spaces are concatenated and split over the block with the two-stage election of variant `S`.
 * This is the `hybrid_threshold=<n>` kernel of `LocalSearchGPURouteThreeOpt` without its candidate path.
 *
 * `hybrid_threshold` is a launch argument without default; the wrapper registers 32, 64 and 128. Exhaustive scan only.
 */

#define THREE_OPT_ROUTE_BLOCK_PHASE 1

#include "intra_route_three_opt.cuh"

extern "C" __global__ void three_opt_route_warp_block_hybrid_kernel(
    int *__restrict__ routes,
    const int *__restrict__ distances,
    const double *__restrict__ coords,
    const int width,
    const int dist_stride,
    const int batch_size,
    const int edge_type_code,
    const int max_iterations,
    const int has_max_distance,
    const double max_route_distance,
    const double omega_l,
    int *__restrict__ ws_int,
    unsigned long long *__restrict__ ws_key,
    const long long ws_int_stride,
    const long long ws_key_stride,
    const int hybrid_threshold)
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
        routes + (size_t)ind_idx * (size_t)width, width, dist, nullptr, 0, table, slots, s_chunk_base,
        has_max_distance != 0, max_route_distance, omega_l, max_iterations, hybrid_threshold, tid, block_size);
}
