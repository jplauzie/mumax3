#include <stdint.h>

// In-place tangent projection per cell: q -= (q.m) m / (m.m).
// Cells with m = 0 (outside the geometry) are left untouched. Independent of any
// per-cell weight such as Ms, so it is the same in every metric.
extern "C" __global__ void
tangentproject(float* __restrict__ qx, float* __restrict__ qy, float* __restrict__ qz,
               float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
               int N) {

    int i = ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    if (i < N) {
        float mm = mx[i] * mx[i] + my[i] * my[i] + mz[i] * mz[i];
        if (mm > 0.0f) {
            float c = (qx[i] * mx[i] + qy[i] * my[i] + qz[i] * mz[i]) / mm;
            qx[i] -= c * mx[i];
            qy[i] -= c * my[i];
            qz[i] -= c * mz[i];
        }
    }
}
