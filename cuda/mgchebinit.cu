#include <stdint.h>
#include "mg_common.h"

// Chebyshev smoother, first step (Saad, Alg. 12.1, Jacobi-preconditioned):
//   r = b - A x   (r = b if zeroX),   d = D^-1 r / theta
extern "C" __global__ void
mgChebInit(float* __restrict__ rx, float* __restrict__ ry, float* __restrict__ rz,
           float* __restrict__ dx, float* __restrict__ dy, float* __restrict__ dz,
           float* __restrict__ bx, float* __restrict__ by, float* __restrict__ bz,
           float* __restrict__ xx, float* __restrict__ xy, float* __restrict__ xz,
           float* __restrict__ wx, float* __restrict__ wy, float* __restrict__ wz,
           float* __restrict__ sig,
           int Nx, int Ny, int Nz, int pbc,
           float invTheta, int zeroX, int N) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int nb[6];
    float w[6];
    mgStencil(i, Nx, Ny, Nz, pbc, wx, wy, wz, nb, w);
    float D = MG_DIAG;

    float r0 = bx[i], r1 = by[i], r2 = bz[i];
    if (!zeroX) {
        r0 -= D * xx[i] - MG_NBSUM(xx);
        r1 -= D * xy[i] - MG_NBSUM(xy);
        r2 -= D * xz[i] - MG_NBSUM(xz);
    }
    rx[i] = r0;
    ry[i] = r1;
    rz[i] = r2;
    float s = invTheta / D;
    dx[i] = s * r0;
    dy[i] = s * r1;
    dz[i] = s * r2;
}
