#include <stdint.h>
#include "mg_common.h"

// sigmaM = Ms * max(m.B_eff, floorB*Ms)   (floorB = SigmaFloor*mu0), 0 in void cells.
// act = 1 in cells with Ms > 0, else 0.
extern "C" __global__ void
mgSigma(float* __restrict__ sigmaM, float* __restrict__ act,
        float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
        float* __restrict__ bx, float* __restrict__ by, float* __restrict__ bz,
        float* __restrict__ Ms, float floorB, int useField, int N) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float ms = Ms[i];
    if (ms > 0.f) {
        float s = floorB * ms;
        if (useField) {
            float mb = mx[i] * bx[i] + my[i] * by[i] + mz[i] * bz[i];
            s = fmaxf(s, mb);
        }
        sigmaM[i] = s * ms;
        act[i] = 1.f;
    } else {
        sigmaM[i] = 0.f;
        act[i] = 0.f;
    }
}
