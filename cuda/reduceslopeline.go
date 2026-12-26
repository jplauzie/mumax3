package cuda

import (
	"unsafe"

	"github.com/mumax/3/cuda/cu"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

var (
	slopePartials unsafe.Pointer // reducecfg.Grid.X floats
	slopeOut      unsafe.Pointer // one float32
	combineCfg    = &config{Grid: cu.Dim3{X: 1, Y: 1, Z: 1}, Block: cu.Dim3{X: 512, Y: 1, Z: 1}}
)

// ensureSlopeBuffers lazily allocates the shared partial-sum and output buffers of the
// slope / weighted-dot reductions. All of them run on the same stream, so sharing is safe.
func ensureSlopeBuffers() int {
	nb := int(reducecfg.Grid.X)
	if slopePartials == nil {
		slopePartials = MemAlloc(int64(nb) * cu.SIZEOF_FLOAT32)
		slopeOut = MemAlloc(cu.SIZEOF_FLOAT32)
	}
	return nb
}

// SlopeAlongLine returns phi'(step) for phi(a) = E(normalize(wa + a*s)):
// sum over cells of Ms (g . s) / |wa + step*s|, with g the gradient at the normalized trial point.
// Without the cell volume (apply it on the host).
func SlopeAlongLine(g, wa, s *data.Slice, ms MSlice, step float32) float64 {
	util.Argument(g.Size() == wa.Size() && g.Size() == s.Size())
	util.Argument(g.NComp() == 3 && wa.NComp() == 3 && s.NComp() == 3)

	nb := ensureSlopeBuffers()

	k_reduceslopeline_partial_async(
		g.DevPtr(X), g.DevPtr(Y), g.DevPtr(Z),
		wa.DevPtr(X), wa.DevPtr(Y), wa.DevPtr(Z),
		s.DevPtr(X), s.DevPtr(Y), s.DevPtr(Z),
		ms.DevPtr(0), ms.Mul(0),
		slopePartials, step, g.Len(), reducecfg)
	k_reduceslopeline_combine_async(slopeOut, slopePartials, nb, combineCfg)

	var out float32
	cu.MemcpyDtoH(unsafe.Pointer(&out), cu.DevicePtr(uintptr(slopeOut)), cu.SIZEOF_FLOAT32)
	return float64(out)
}

// SlopeAlongCayley returns phi'(step) for phi(a) = E(m(a)) along the Cayley curve
//
//	m(a) = ((4 - a^2|s|^2) m0 + 4 a s) / (4 + a^2|s|^2)      (the curve cuda.Minimize walks)
//
// i.e. sum over cells of 4 Ms [(4 - a^2 S)(g.s) - 4 a S (g.m0)] / (4 + a^2 S)^2, S = |s|^2 per cell,
// with g the (positive) gradient = -torque at the trial point m(step). Without the cell volume
// (apply it on the host). Requires s . m0 = 0 per cell.
func SlopeAlongCayley(g, m0, s *data.Slice, ms MSlice, step float32) float64 {
	util.Argument(g.Size() == m0.Size() && g.Size() == s.Size())
	util.Argument(g.NComp() == 3 && m0.NComp() == 3 && s.NComp() == 3)

	nb := ensureSlopeBuffers()

	k_reduceslopecayley_partial_async(
		g.DevPtr(X), g.DevPtr(Y), g.DevPtr(Z),
		m0.DevPtr(X), m0.DevPtr(Y), m0.DevPtr(Z),
		s.DevPtr(X), s.DevPtr(Y), s.DevPtr(Z),
		ms.DevPtr(0), ms.Mul(0),
		slopePartials, step, g.Len(), reducecfg)
	k_reduceslopeline_combine_async(slopeOut, slopePartials, nb, combineCfg)

	var out float32
	cu.MemcpyDtoH(unsafe.Pointer(&out), cu.DevicePtr(uintptr(slopeOut)), cu.SIZEOF_FLOAT32)
	return float64(out)
}

// WeightedDotInto computes dst[0] = sum_i Ms_i (a_i . b_i) into a 1-float device buffer,
// without copying back to the host. No cell-volume factor: it cancels in the ratios
// L-BFGS forms. It overwrites dst and is deterministic.
func WeightedDotInto(a, b *data.Slice, ms MSlice, dst unsafe.Pointer) {
	util.Argument(a.Size() == b.Size())
	util.Argument(a.NComp() == 3 && b.NComp() == 3)

	nb := ensureSlopeBuffers()

	k_reduceweighteddot_partial_async(
		a.DevPtr(X), a.DevPtr(Y), a.DevPtr(Z),
		b.DevPtr(X), b.DevPtr(Y), b.DevPtr(Z),
		ms.DevPtr(0), ms.Mul(0),
		slopePartials, a.Len(), reducecfg)
	k_reduceslopeline_combine_async(dst, slopePartials, nb, combineCfg)
}

// WeightedDot returns sum_i Ms_i (a_i . b_i) on the host (one sync). See WeightedDotInto.
func WeightedDot(a, b *data.Slice, ms MSlice) float64 {
	ensureSlopeBuffers() // slopeOut is read as an argument below, before WeightedDotInto could allocate it
	WeightedDotInto(a, b, ms, slopeOut)
	return CopybackScalar(slopeOut)
}
