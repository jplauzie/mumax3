#include <stdint.h>
#include "amul.h"
#include "reduceslopeline.h"

// Level 1 of the Ms-weighted dot product  <a,b> = sum_i Ms_i (a_i . b_i)  (no cell-volume factor).
// Per-thread Kahan sum, warp-shuffle block reduction, one partial per block.
// Deterministic: no atomics, fixed reduction order. The partials are combined by
// reduceslopeline_combine (double accumulation), see WeightedDotInto in reduceslopeline.go.
extern "C" __global__ void
reduceweighteddot_partial(float* __restrict__ ax, float* __restrict__ ay, float* __restrict__ az,
                          float* __restrict__ bx, float* __restrict__ by, float* __restrict__ bz,
                          float* __restrict__ ms, float ms_mul,
                          float* __restrict__ partial, int n) {

    float sum = 0.0f, comp = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float ab = ax[i] * bx[i] + ay[i] * by[i] + az[i] * bz[i];
        kahanAdd(sum, comp, amul(ms, ms_mul, i) * ab);
    }

    sum = blockReduceSum<float>(sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}
