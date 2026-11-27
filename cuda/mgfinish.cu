#include <stdint.h>
#include "mg_common.h"

// p = Proj_m(x) = x - (m.x) m / |m|^2, and p = 0 in void cells.
extern "C" __global__ void
mgFinish(float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
         float* __restrict__ xx, float* __restrict__ xy, float* __restrict__ xz,
         float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
         float* __restrict__ Ms, int N) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float ax = xx[i], ay = xy[i], az = xz[i];
    float m0 = mx[i], m1 = my[i], m2 = mz[i];
    float mm = m0 * m0 + m1 * m1 + m2 * m2;
    // void cells: Ms <= 0, or m == 0 (e.g. outside the geometry): no search direction
    if (!(Ms[i] > 0.f) || !(mm > 0.f)) {
        px[i] = 0.f;
        py[i] = 0.f;
        pz[i] = 0.f;
        return;
    }
    float c = (m0 * ax + m1 * ay + m2 * az) / mm;
    px[i] = ax - c * m0;
    py[i] = ay - c * m1;
    pz[i] = az - c * m2;
}
