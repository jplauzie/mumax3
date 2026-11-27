#include <stdint.h>
#include "mg_common.h"

// r = b - A x
extern "C" __global__ void
mgResidual(float* __restrict__ rx, float* __restrict__ ry, float* __restrict__ rz,
           float* __restrict__ bx, float* __restrict__ by, float* __restrict__ bz,
           float* __restrict__ xx, float* __restrict__ xy, float* __restrict__ xz,
           float* __restrict__ wx, float* __restrict__ wy, float* __restrict__ wz,
           float* __restrict__ sig,
           int Nx, int Ny, int Nz, int pbc, int N) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int nb[6];
    float w[6];
    mgStencil(i, Nx, Ny, Nz, pbc, wx, wy, wz, nb, w);
    float D = MG_DIAG;
    rx[i] = bx[i] - (D * xx[i] - MG_NBSUM(xx));
    ry[i] = by[i] - (D * xy[i] - MG_NBSUM(xy));
    rz[i] = bz[i] - (D * xz[i] - MG_NBSUM(xz));
}
