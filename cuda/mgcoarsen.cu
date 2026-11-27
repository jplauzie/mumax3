#include <stdint.h>
#include "mg_common.h"

// Coarse cell (Ix,Iy,Iz) aggregates fine cells [I*f, min(I*f+f, Nf)) per axis, f in {1,2}.
//   sig_c      = sum of fine sig
//   w_c(+d)    = fac_d * sum of fine +d weights of the aggregate's last layer along d
// fac_d is the coarse-weight scale (1 if d is not coarsened, CoarseFactor otherwise).
// Faces along an axis that has become size 1 are dropped.
extern "C" __global__ void
mgCoarsen(float* __restrict__ cwx, float* __restrict__ cwy, float* __restrict__ cwz,
          float* __restrict__ csig,
          float* __restrict__ fwx, float* __restrict__ fwy, float* __restrict__ fwz,
          float* __restrict__ fsig,
          int Nxf, int Nyf, int Nzf, int Nxc, int Nyc, int Nzc,
          int fx, int fy, int fz,
          float facx, float facy, float facz, int Nc) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= Nc) return;

    int Ix = i % Nxc;
    int Iy = (i / Nxc) % Nyc;
    int Iz = i / (Nxc * Nyc);

    int x0 = Ix * fx, x1 = min(x0 + fx, Nxf);
    int y0 = Iy * fy, y1 = min(y0 + fy, Nyf);
    int z0 = Iz * fz, z1 = min(z0 + fz, Nzf);

    float s = 0.f, sx = 0.f, sy = 0.f, sz = 0.f;
    for (int iz = z0; iz < z1; iz++) {
        for (int iy = y0; iy < y1; iy++) {
            for (int ix = x0; ix < x1; ix++) {
                int j = (iz * Nyf + iy) * Nxf + ix;
                s += fsig[j];
                if (ix == x1 - 1) sx += fwx[j];
                if (iy == y1 - 1) sy += fwy[j];
                if (iz == z1 - 1) sz += fwz[j];
            }
        }
    }
    csig[i] = s;
    cwx[i] = (Nxc > 1) ? sx * facx : 0.f;
    cwy[i] = (Nyc > 1) ? sy * facy : 0.f;
    cwz[i] = (Nzc > 1) ? sz * facz : 0.f;
}
