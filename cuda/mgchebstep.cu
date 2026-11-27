#include <stdint.h>
#include "mg_common.h"

// Chebyshev smoother, one step. Neighbours are read only from dIn, so no races:
//   x += dIn;  r -= A dIn;  dOut = c1 dIn + c2 D^-1 r
// with c1 = rho_{k+1} rho_k and c2 = 2 rho_{k+1} / delta.
// After the step r = b - A x holds exactly (used for restriction).
extern "C" __global__ void
mgChebStep(float* __restrict__ xx, float* __restrict__ xy, float* __restrict__ xz,
           float* __restrict__ rx, float* __restrict__ ry, float* __restrict__ rz,
           float* __restrict__ dinx, float* __restrict__ diny, float* __restrict__ dinz,
           float* __restrict__ doutx, float* __restrict__ douty, float* __restrict__ doutz,
           float* __restrict__ wx, float* __restrict__ wy, float* __restrict__ wz,
           float* __restrict__ sig,
           int Nx, int Ny, int Nz, int pbc,
           float c1, float c2, int N) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int nb[6];
    float w[6];
    mgStencil(i, Nx, Ny, Nz, pbc, wx, wy, wz, nb, w);
    float D = MG_DIAG;
    float invD = 1.f / D;

    float d0 = dinx[i], d1 = diny[i], d2 = dinz[i];
    float Ad0 = D * d0 - MG_NBSUM(dinx);
    float Ad1 = D * d1 - MG_NBSUM(diny);
    float Ad2 = D * d2 - MG_NBSUM(dinz);

    xx[i] += d0;
    xy[i] += d1;
    xz[i] += d2;

    float r0 = rx[i] - Ad0;
    float r1 = ry[i] - Ad1;
    float r2 = rz[i] - Ad2;
    rx[i] = r0;
    ry[i] = r1;
    rz[i] = r2;

    float s = c2 * invD;
    doutx[i] = c1 * d0 + s * r0;
    douty[i] = c1 * d1 + s * r1;
    doutz[i] = c1 * d2 + s * r2;
}
