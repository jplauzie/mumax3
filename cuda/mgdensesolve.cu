#include <stdint.h>
#include "mg_common.h"

// Coarsest level: x = Ainv b, with Ainv a dense, symmetric Nc x Nc matrix.
extern "C" __global__ void
mgDenseSolve(float* __restrict__ xx, float* __restrict__ xy, float* __restrict__ xz,
             float* __restrict__ bx, float* __restrict__ by, float* __restrict__ bz,
             float* __restrict__ ainv, int Nc) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= Nc) return;
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int j = 0; j < Nc; j++) {
        float a = ainv[j * Nc + i]; // Ainv is symmetric: reading the column keeps the accesses coalesced
        ax += a * bx[j];
        ay += a * by[j];
        az += a * bz[j];
    }
    xx[i] = ax;
    xy[i] = ay;
    xz[i] = az;
}

// Entry / exit of the preconditioner
