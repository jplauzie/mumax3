#include <stdint.h>
#include "mg_common.h"

// b = scale * Ms * tau   (the system solved is A p = Ms*sigRef*tau, so P ~ identity on smooth modes)
extern "C" __global__ void
mgRhs(float* __restrict__ bx, float* __restrict__ by, float* __restrict__ bz,
      float* __restrict__ tx, float* __restrict__ ty, float* __restrict__ tz,
      float* __restrict__ Ms, float scale, int N) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float ms = Ms[i];
    float s = (ms > 0.f) ? scale * ms : 0.f;
    bx[i] = s * tx[i];
    by[i] = s * ty[i];
    bz[i] = s * tz[i];
}
