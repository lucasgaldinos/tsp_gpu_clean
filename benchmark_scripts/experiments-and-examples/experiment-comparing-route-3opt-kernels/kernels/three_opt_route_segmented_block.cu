/**
 * Variant `S` of the intra-route 3-opt experiment: one block per individual, the triple spaces of ALL its routes
 * concatenated into one linear index and split into equal contiguous chunks over the block threads (`Task 18.6`).
 *
 * The algorithm is the block phase of this folder's frozen `intra_route_three_opt.cuh` (`route_segmented_passes`):
 * route boundaries found once, a two-stage per-route `atomicMin` election (steepest delta, then the smallest 64-bit rank
 * among the moves of that delta, so no instance size or route length is rejected), every route applies its own steepest
 * move in the same pass, converged routes leave the index space, a constant number of block barriers per pass. `src/`
 * keeps this code for the routes above `hybrid_threshold`; this entry point sends EVERY route to it
 * (`warp_max_customers == 0`), so `LocalSearchGPURouteThreeOptSegmentedBlock` can be timed next to the warp variants
 * through one wrapper.
 *
 * Exhaustive scan only (no `candidate_k`).
 */

#define THREE_OPT_ROUTE_BLOCK_PHASE 1

#include "intra_route_three_opt.cuh"

extern "C" __global__ void three_opt_route_segmented_block_kernel(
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
    const long long ws_key_stride)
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
        has_max_distance != 0, max_route_distance, omega_l, max_iterations, 0, tid, block_size);
}
