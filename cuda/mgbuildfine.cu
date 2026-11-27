#include <stdint.h>
#include "mg_common.h"

// Builds the fine-level operator. aexLUT[r1*256+r2] holds 2*A_ij (J/m) for the region pair,
// so w = 2*A/d^2 in J/m^3, the same units as sig = Ms*sigma.
extern "C" __global__ void
mgBuildFine(float* __restrict__ wx, float* __restrict__ wy, float* __restrict__ wz,
            float* __restrict__ sig,
            float* __restrict__ Ms, float* __restrict__ sigmaM,
            uint8_t* __restrict__ regions, float* __restrict__ aexLUT,
            int Nx, int Ny, int Nz,
            float idx2, float idy2, float idz2,
            int pbc, float voidSig, int N) {
    int i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    int ix = i % Nx;
    int iy = (i / Nx) % Ny;
    int iz = i / (Nx * Ny);

    float ms = Ms[i];
    bool active = ms > 0.f;
    sig[i] = active ? sigmaM[i] : voidSig;

    float w[3] = {0.f, 0.f, 0.f};
    if (active) {
        int r0 = regions[i];
        int ic[3]  = {ix, iy, iz};
        int n[3]   = {Nx, Ny, Nz};
        int st[3]  = {1, Nx, Nx * Ny};
        int per[3] = {pbc & MG_PBCX, pbc & MG_PBCY, pbc & MG_PBCZ};
        float inv[3] = {idx2, idy2, idz2};
        for (int d = 0; d < 3; d++) {
            if (n[d] <= 1) continue;
            int p = ic[d] + 1;
            if (p >= n[d]) {
                if (!per[d]) continue;
                p = 0;
            }
            int j = i + (p - ic[d]) * st[d];
            if (Ms[j] > 0.f) {
                w[d] = aexLUT[r0 * 256 + regions[j]] * inv[d];
            }
        }
    }
    wx[i] = w[0];
    wy[i] = w[1];
    wz[i] = w[2];
}

// Coarse level construction (aggregation, Galerkin with a per-face scale factor)
