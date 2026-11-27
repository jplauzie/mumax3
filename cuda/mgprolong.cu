#include <stdint.h>
#include "mg_common.h"

// x += P xc : piecewise-constant prolongation.
extern "C" __global__ void
mgProlong(float* __restrict__ xx, float* __restrict__ xy, float* __restrict__ xz,
          float* __restrict__ cx, float* __restrict__ cy, float* __restrict__ cz,
          int Nxf, int Nyf, int Nzf, int Nxc, int Nyc, int Nzc,
          int fx, int fy, int fz, int Nf) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= Nf) return;

    int ix = i % Nxf;
    int iy = (i / Nxf) % Nyf;
    int iz = i / (Nxf * Nyf);
    int c = ((iz / fz) * Nyc + (iy / fy)) * Nxc + (ix / fx);

    xx[i] += cx[c];
    xy[i] += cy[c];
    xz[i] += cz[c];
}

// Smoother and residual
