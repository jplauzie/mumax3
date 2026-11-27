#include <stdint.h>
#include "mg_common.h"

// bc = R r : sum of the fine values in each aggregate (3 components). No atomics needed.
extern "C" __global__ void
mgRestrict(float* __restrict__ bcx, float* __restrict__ bcy, float* __restrict__ bcz,
           float* __restrict__ rx, float* __restrict__ ry, float* __restrict__ rz,
           int Nxf, int Nyf, int Nzf, int Nxc, int Nyc, int Nzc,
           int fx, int fy, int fz, int Nc) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= Nc) return;

    int Ix = i % Nxc;
    int Iy = (i / Nxc) % Nyc;
    int Iz = i / (Nxc * Nyc);

    int x0 = Ix * fx, x1 = min(x0 + fx, Nxf);
    int y0 = Iy * fy, y1 = min(y0 + fy, Nyf);
    int z0 = Iz * fz, z1 = min(z0 + fz, Nzf);

    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int iz = z0; iz < z1; iz++) {
        for (int iy = y0; iy < y1; iy++) {
            for (int ix = x0; ix < x1; ix++) {
                int j = (iz * Nyf + iy) * Nxf + ix;
                ax += rx[j];
                ay += ry[j];
                az += rz[j];
            }
        }
    }
    bcx[i] = ax;
    bcy[i] = ay;
    bcz[i] = az;
}
