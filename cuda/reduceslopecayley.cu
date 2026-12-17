#include <stdint.h>
#include "amul.h"
#include "reduceslopeline.h"

// Level 1 of phi'(a) for phi(a) = E(m(a)) along the Cayley curve
//   m(a) = [(4 - a^2 S) m0 + 4 a s] / (4 + a^2 S),   S = |s|^2 (per cell),
// without the cell-volume factor (applied on the host in float64).
//
// Chain rule: dE/da = V Ms g . dm/da with g = -torque the (positive) gradient at the trial
// point m(a), tangent to m(a), and
//   dm/da = 4 [ (4 - a^2 S) s - 4 a S m0 ] / (4 + a^2 S)^2.
// The m0 term does not vanish because g is tangent to m(a), not to m0.
// Per cell:  4 Ms [ (4 - a^2 S)(g.s) - 4 a S (g.m0) ] / (4 + a^2 S)^2.
// Sign: g (gradient) is used directly. Callers that hold the torque t = -g must pass -t.
// Assumes s . m0 = 0 per cell (s tangent to m0), so |m(a)| = 1 exactly. At a = 0 this reduces to Ms g.s.
// One partial per block; combine with reduceslopeline_combine.
extern "C" __global__ void
reduceslopecayley_partial(float* __restrict__ gx,  float* __restrict__ gy,  float* __restrict__ gz,
                          float* __restrict__ m0x, float* __restrict__ m0y, float* __restrict__ m0z,
                          float* __restrict__ sx,  float* __restrict__ sy,  float* __restrict__ sz,
                          float* __restrict__ ms,  float ms_mul,
                          float* __restrict__ partial, float a, int n) {

    float sum = 0.0f, comp = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float S   = sx[i] * sx[i] + sy[i] * sy[i] + sz[i] * sz[i];
        float gs  = gx[i] * sx[i]  + gy[i] * sy[i]  + gz[i] * sz[i];
        float gm0 = gx[i] * m0x[i] + gy[i] * m0y[i] + gz[i] * m0z[i];
        float a2S = a * a * S;
        float D   = 4.0f + a2S;
        kahanAdd(sum, comp, 4.0f * amul(ms, ms_mul, i) * ((4.0f - a2S) * gs - 4.0f * a * S * gm0) / (D * D));
    }

    sum = blockReduceSum<float>(sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}
