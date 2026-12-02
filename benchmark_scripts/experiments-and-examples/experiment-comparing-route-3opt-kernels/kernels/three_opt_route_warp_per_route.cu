/**
 * Variant `C` of the intra-route 3-opt experiment: one warp per route, routes taken from a block-level queue
 * (`Task 18.6`). Each route's triples are split in equal contiguous chunks over the 32 lanes, the steepest move is
 * elected with `__shfl_xor_sync` on the `(delta, rank, case)` tuple and applied with `__syncwarp`
 * (`warp_route_queue` of this folder's frozen `intra_route_three_opt.cuh`); no `__syncthreads` is reachable from the
 * divergent per-warp code. The row's route boundaries, route copies and write-back are the block-wide steps of the same
 * header. This is the `hybrid_threshold=None` kernel of `LocalSearchGPURouteThreeOpt` without its candidate path.
 *
 * Block size: a multiple of 32. Exhaustive scan only (no `candidate_k`).
 */

#include "intra_route_three_opt.cuh"

extern "C" __global__ void three_opt_route_warp_per_route_kernel(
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
        has_max_distance != 0, max_route_distance, omega_l, max_iterations, 0x7fffffff, tid, block_size);
}
