#include <stdint.h>
#ifndef MG_COMMON_H
#define MG_COMMON_H
// Aggregation multigrid preconditioner for the minimizer.
//
// Scalar operator, applied identically to the 3 components of a vector field:
//
//     (A x)_i = sig_i x_i + sum_faces w_f (x_i - x_nbr)
//             = D_i x_i - sum_faces w_f x_nbr,     D_i = sig_i + sum_faces w_f
//
// wx[i] is the conductance between cell i and its +x neighbour (likewise wy, wz).
// A face that does not exist (free boundary, void cell, size-1 axis) stores weight 0,
// which gives Neumann boundaries and decoupled voids for free.
// The -face weight of cell i is the +face weight of its neighbour.
//
// Parameter lists deliberately avoid 'const' and 'bool' so cuda2go can parse them.


#define MG_PBCX 1
#define MG_PBCY 2
#define MG_PBCZ 4

// Neighbours (+ and -) along one axis. Missing neighbours return the cell itself with weight 0.
__device__ __forceinline__ void
mgAxis(int ic, int n, int stride, int per, int i, const float* __restrict__ w,
       int* nbp, int* nbm, float* wp, float* wm) {
    bool hp = (n > 1), hm = (n > 1);
    int p = ic + 1, m = ic - 1;
    if (p >= n) { if (per) { p = 0; } else { hp = false; } }
    if (m < 0)  { if (per) { m = n - 1; } else { hm = false; } }
    *nbp = hp ? i + (p - ic) * stride : i;
    *nbm = hm ? i + (m - ic) * stride : i;
    *wp  = hp ? w[i] : 0.f;
    *wm  = hm ? w[*nbm] : 0.f;
}

__device__ __forceinline__ void
mgStencil(int i, int Nx, int Ny, int Nz, int pbc,
          const float* __restrict__ wx, const float* __restrict__ wy, const float* __restrict__ wz,
          int* nb, float* w) {
    int ix = i % Nx;
    int iy = (i / Nx) % Ny;
    int iz = i / (Nx * Ny);
    mgAxis(ix, Nx, 1,       pbc & MG_PBCX, i, wx, &nb[0], &nb[1], &w[0], &w[1]);
    mgAxis(iy, Ny, Nx,      pbc & MG_PBCY, i, wy, &nb[2], &nb[3], &w[2], &w[3]);
    mgAxis(iz, Nz, Nx * Ny, pbc & MG_PBCZ, i, wz, &nb[4], &nb[5], &w[4], &w[5]);
}

#define MG_NBSUM(a) (w[0]*a[nb[0]] + w[1]*a[nb[1]] + w[2]*a[nb[2]] + \
                     w[3]*a[nb[3]] + w[4]*a[nb[4]] + w[5]*a[nb[5]])
#define MG_DIAG (sig[i] + w[0] + w[1] + w[2] + w[3] + w[4] + w[5])


// ---------------------------------------------------------------------------
// Setup kernels (fine level)
// ---------------------------------------------------------------------------

#endif
