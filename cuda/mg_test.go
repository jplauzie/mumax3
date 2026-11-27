package cuda

// Standalone tests of the multigrid V-cycle on random operators with voids,
// coefficient jumps, odd sizes and periodic boundaries.
//
//   cd cuda && go test -run TestMG -v
//
// A single test function is used on purpose: it keeps everything on one goroutine/OS thread,
// which the CUDA context requires.

import (
	"math"
	"math/rand"
	"testing"

	"github.com/mumax/3/data"
)

func mgRand(rng *rand.Rand, nc int, size [3]int) *data.Slice {
	h := data.NewSlice(nc, size)
	for c := 0; c < nc; c++ {
		v := h.Host()[c]
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
	}
	d := NewSlice(nc, size)
	data.Copy(d, h)
	return d
}

// random SPD operator: log-uniform coefficients in [1,100], 3% void cells, harmonic-mean weights.
func mgRandOperator(rng *rand.Rand, size, pbc [3]int) (wx, wy, wz, sig *data.Slice) {
	N := size[0] * size[1] * size[2]
	c := make([]float64, N)
	for i := range c {
		if rng.Float64() < 0.03 {
			c[i] = 0
		} else {
			c[i] = math.Exp(rng.Float64() * math.Log(100))
		}
	}
	hw := [3]*data.Slice{data.NewSlice(1, size), data.NewSlice(1, size), data.NewSlice(1, size)}
	hs := data.NewSlice(1, size)
	stride := [3]int{1, size[0], size[0] * size[1]}
	for iz := 0; iz < size[2]; iz++ {
		for iy := 0; iy < size[1]; iy++ {
			for ix := 0; ix < size[0]; ix++ {
				i := (iz*size[1]+iy)*size[0] + ix
				idx := [3]int{ix, iy, iz}
				for d := 0; d < 3; d++ {
					w := 0.0
					p := idx[d] + 1
					ok := size[d] > 1
					if p >= size[d] {
						if pbc[d] != 0 {
							p = 0
						} else {
							ok = false
						}
					}
					if ok {
						j := i + (p-idx[d])*stride[d]
						if c[i] > 0 && c[j] > 0 {
							w = 2 * c[i] * c[j] / (c[i] + c[j])
						}
					}
					hw[d].Host()[0][i] = float32(w)
				}
				if c[i] > 0 {
					hs.Host()[0][i] = float32(0.2 + rng.Float64())
				} else {
					hs.Host()[0][i] = 1
				}
			}
		}
	}
	up := func(h *data.Slice) *data.Slice {
		d := NewSlice(1, size)
		data.Copy(d, h)
		return d
	}
	return up(hw[0]), up(hw[1]), up(hw[2]), up(hs)
}

// dst = s1*a + s2*b (safe when dst aliases a or b)
func mgLin(dst, a *data.Slice, s1 float32, b *data.Slice, s2 float32) {
	tmp := Buffer(dst.NComp(), dst.Size())
	Madd2(tmp, a, b, s1, s2)
	data.Copy(dst, tmp)
	Recycle(tmp)
}

func testMGCase(t *testing.T, rng *rand.Rand, size, pbc [3]int) {
	g := NewMG(size, [3]float64{1, 1, 1}, pbc, DefaultMGConfig())
	defer g.Free()
	wx, wy, wz, sig := mgRandOperator(rng, size, pbc)
	g.SetOperator(wx, wy, wz, sig)
	t.Logf("size %v pbc %v: %s", size, pbc, g.Info())

	// 1. symmetry and positivity of the V-cycle
	u, v := mgRand(rng, 3, size), mgRand(rng, 3, size)
	Pu, Pv := NewSlice(3, size), NewSlice(3, size)
	g.VCycle(Pu, u)
	g.VCycle(Pv, v)
	a, b := float64(Dot(u, Pv)), float64(Dot(Pu, v))
	rel := math.Abs(a-b) / math.Max(math.Abs(a), math.Abs(b))
	if rel > 1e-3 {
		t.Errorf("  V-cycle not symmetric: <u,Pv>=%g <Pu,v>=%g (rel %g)", a, b, rel)
	}
	if Dot(u, Pu) <= 0 || Dot(v, Pv) <= 0 {
		t.Errorf("  V-cycle not positive definite")
	}

	// 2. PCG with the V-cycle as preconditioner
	applyA := func(dst, x *data.Slice) {
		zero := Buffer(3, size)
		Zero(zero)
		g.Residual(dst, zero, x) // dst = -A x
		mgLin(dst, dst, -1, dst, 0)
		Recycle(zero)
	}
	rhs := mgRand(rng, 3, size)
	x := NewSlice(3, size)
	Zero(x)
	r := NewSlice(3, size)
	data.Copy(r, rhs)
	z := NewSlice(3, size)
	g.VCycle(z, r)
	p := NewSlice(3, size)
	data.Copy(p, z)
	Ap := NewSlice(3, size)
	rz := Dot(r, z)
	r0 := math.Sqrt(float64(Dot(r, r)))
	it := 0
	for ; it < 100; it++ {
		applyA(Ap, p)
		alpha := rz / Dot(p, Ap)
		mgLin(x, x, 1, p, alpha)
		mgLin(r, r, 1, Ap, -alpha)
		if math.Sqrt(float64(Dot(r, r))) < 1e-4*r0 {
			it++
			break
		}
		g.VCycle(z, r)
		rzNew := Dot(r, z)
		beta := rzNew / rz
		rz = rzNew
		mgLin(p, z, 1, p, beta)
	}
	t.Logf("  PCG: %d iterations to reduce the residual by 1e-4", it)
	if it >= 60 {
		t.Errorf("  PCG needed %d iterations, preconditioner is too weak", it)
	}

	for _, s := range []*data.Slice{u, v, Pu, Pv, rhs, x, r, z, p, Ap, wx, wy, wz, sig} {
		s.Free()
	}
}

func TestMG(t *testing.T) {
	Init(0)
	rng := rand.New(rand.NewSource(1))
	cases := []struct{ size, pbc [3]int }{
		{[3]int{32, 32, 1}, [3]int{0, 0, 0}},
		{[3]int{64, 48, 1}, [3]int{1, 1, 0}},
		{[3]int{45, 38, 3}, [3]int{1, 0, 1}},
		{[3]int{128, 128, 4}, [3]int{0, 0, 0}},
		{[3]int{256, 256, 2}, [3]int{1, 1, 0}},
	}
	for _, c := range cases {
		testMGCase(t, rng, c.size, c.pbc)
	}
}
