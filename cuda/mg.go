package cuda

// Aggregation multigrid preconditioner (see mg.cu for the operator definition).
//
//   Setup():  builds the fine operator from Ms, regions, exchange LUT and sigma,
//             then Galerkin-like coarse operators by 2x2x2 aggregation.
//   Apply():  p = Proj_m( sigRef * (sig*Ms-weighted V-cycle solve) ) applied to a tangent torque.
//
// The V-cycle is a fixed, symmetric, positive-definite linear operator
// (same Chebyshev polynomial before/after, restriction = prolongation^T,
// SPD coarse operators, exact dense solve on the coarsest level).

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/mumax/3/data"
)

const (
	mgNReg = 256 // number of regions (size of the exchange LUT is mgNReg^2)
	mgMu0  = 4 * math.Pi * 1e-7
)

// MGPoolLevel0 puts the fine-level V-cycle workspace (x, b, r, d1, d2) on the engine's buffer pool
// instead of persistent allocations. This shares memory with other temporaries, but takes 15
// pointers from the pool's hard limit (buffer.go), so that limit may need raising. Coarse levels
// always use persistent workspace. Read when the MG is created.
var MGPoolLevel0 = false

// MGConfig holds the tunable parameters.
type MGConfig struct {
	ChebDegree   int     // degree of the Chebyshev smoother (pre and post), default 2
	ChebLowFrac  float64 // lower edge of the smoothed interval as fraction of lambda_max (=2), default 0.25
	CoarsestMax  int     // stop coarsening when a level has at most this many cells (dense inverse), default 256
	CoarseFactor float64 // scale of coarse face weights in coarsened directions, default 0.5
	SigmaFloor   float64 // sigma >= SigmaFloor * mu0 * Ms (Tesla), default 0.05
}

func DefaultMGConfig() MGConfig {
	return MGConfig{ChebDegree: 2, ChebLowFrac: 0.25, CoarsestMax: 256, CoarseFactor: 0.5, SigmaFloor: 0.05}
}

type mgLevel struct {
	n          [3]int
	N          int
	cell       [3]float64
	f          [3]int      // coarsening factors (1 or 2) towards the next level
	wx, wy, wz *data.Slice // +face conductances (1 component)
	sig        *data.Slice // diagonal shift sigma*Ms summed over the aggregate
	ainv       *data.Slice // dense inverse, coarsest level only
	// persistent V-cycle workspace (3 components). Deliberately not taken from the engine's
	// buffer pool, which has a hard limit on the number of buffers. r, d1, d2 are not needed on
	// the coarsest level (dense solve).
	x, b, r, d1, d2 *data.Slice
}

// MG is the multigrid preconditioner.
type MG struct {
	cfg     MGConfig
	pool0   bool // fine-level workspace comes from the buffer pool
	size    [3]int
	cell    [3]float64
	pbc     int // bitmask: 1=x, 2=y, 4=z
	lv      []*mgLevel
	ms      *data.Slice // copy of Ms (1 component)
	sigRef  float32     // M-weighted mean sigma (Tesla): scales the rhs so that P ~ identity on smooth modes
	voidSig float32     // diagonal placeholder for void cells
	nActive int         // number of cells with Ms > 0 (set by Setup)
}

func mgPtr3(s *data.Slice) [3]unsafe.Pointer {
	return [3]unsafe.Pointer{s.DevPtr(X), s.DevPtr(Y), s.DevPtr(Z)}
}

// NewMG plans the level hierarchy and allocates the operator storage.
func NewMG(size [3]int, cell [3]float64, pbc [3]int, cfg MGConfig) *MG {
	if cfg.ChebDegree < 1 {
		cfg.ChebDegree = 2
	}
	if !(cfg.ChebLowFrac > 0 && cfg.ChebLowFrac < 1) {
		cfg.ChebLowFrac = 0.25
	}
	if cfg.CoarsestMax < 8 {
		cfg.CoarsestMax = 8
	}
	if cfg.CoarsestMax > 1024 {
		cfg.CoarsestMax = 1024
	}
	if !(cfg.CoarseFactor > 0) {
		cfg.CoarseFactor = 0.5
	}
	g := &MG{cfg: cfg, size: size, cell: cell, pool0: MGPoolLevel0}
	for d := 0; d < 3; d++ {
		if pbc[d] != 0 {
			g.pbc |= 1 << uint(d)
		}
	}
	g.plan()
	for l, L := range g.lv {
		L.wx, L.wy, L.wz, L.sig = NewSlice(1, L.n), NewSlice(1, L.n), NewSlice(1, L.n), NewSlice(1, L.n)
		Zero(L.wx)
		Zero(L.wy)
		Zero(L.wz)
		Zero(L.sig)
		if l == 0 && g.pool0 {
			continue // level 0 workspace is taken from the pool on each Apply
		}
		L.x, L.b = NewSlice(3, L.n), NewSlice(3, L.n)
		if l < len(g.lv)-1 {
			L.r, L.d1, L.d2 = NewSlice(3, L.n), NewSlice(3, L.n), NewSlice(3, L.n)
		}
	}
	return g
}

// plan decides the semi-coarsening: coarsen axis d if it has more than one cell and its
// cell size is within 1.5x of the smallest cell size (strongest coupling is coarsened first).
func (g *MG) plan() {
	n := g.size
	c := g.cell
	for len(g.lv) < 40 {
		L := &mgLevel{n: n, N: n[0] * n[1] * n[2], cell: c, f: [3]int{1, 1, 1}}
		g.lv = append(g.lv, L)
		if L.N <= g.cfg.CoarsestMax {
			break
		}
		dmin := math.Inf(1)
		for d := 0; d < 3; d++ {
			if n[d] > 1 && c[d] < dmin {
				dmin = c[d]
			}
		}
		any := false
		for d := 0; d < 3; d++ {
			if n[d] > 1 && c[d] <= 1.5*dmin {
				L.f[d] = 2
				any = true
			}
		}
		if !any {
			break
		}
		for d := 0; d < 3; d++ {
			if L.f[d] == 2 {
				n[d] = (n[d] + 1) / 2
				c[d] *= 2
			}
		}
	}
}

// Info returns a one-line description of the hierarchy.
func (g *MG) Info() string {
	s := "multigrid levels:"
	for i, L := range g.lv {
		if i > 0 {
			s += " ->"
		}
		s += fmt.Sprintf(" %dx%dx%d", L.n[0], L.n[1], L.n[2])
	}
	if g.nActive > 0 {
		s += fmt.Sprintf(" (cells with Ms>0: %d of %d)", g.nActive, g.lv[0].N)
	}
	return s
}

// Setup builds the operator hierarchy.
//   m, beff: magnetization and effective field (beff may be nil: then sigma = SigmaFloor*mu0*Ms)
//   ms:      per-cell Ms (1 component, A/m); Ms <= 0 marks void cells
//   regions: region index per cell
//   aexLUT:  mgNReg*mgNReg values 2*A_ij (J/m) for each region pair, including any inter-region scaling
func (g *MG) Setup(m, beff, ms *data.Slice, regions *Bytes, aexLUT []float32) error {
	if len(aexLUT) != mgNReg*mgNReg {
		return fmt.Errorf("multigrid: exchange LUT must have %d entries, got %d", mgNReg*mgNReg, len(aexLUT))
	}
	L0 := g.lv[0]
	N := L0.N
	cfg := make1DConf(N)

	if g.ms == nil {
		g.ms = NewSlice(1, g.size)
	}
	data.Copy(g.ms, ms)

	sigmaM := Buffer(1, g.size)
	act := Buffer(1, g.size)
	defer Recycle(sigmaM)
	defer Recycle(act)

	useField := 1
	b := beff
	if beff == nil {
		useField = 0
		b = m // dummy pointers, never read
	}
	M3, B3 := mgPtr3(m), mgPtr3(b)
	k_mgSigma_async(sigmaM.DevPtr(0), act.DevPtr(0),
		M3[X], M3[Y], M3[Z], B3[X], B3[Y], B3[Z],
		g.ms.DevPtr(0), float32(g.cfg.SigmaFloor*mgMu0), useField, N, cfg)

	sumS := float64(Sum(sigmaM))
	nAct := float64(Sum(act))
	sumMs := float64(Sum(g.ms))
	if nAct < 0.5 || !(sumS > 0) || !(sumMs > 0) {
		return fmt.Errorf("multigrid: no magnetic cells (Ms > 0) found")
	}
	g.nActive = int(nAct + 0.5)
	g.voidSig = float32(sumS / nAct)
	g.sigRef = float32(sumS / sumMs)

	lut := Buffer(1, [3]int{mgNReg, mgNReg, 1})
	defer Recycle(lut)
	data.Copy(lut, data.SliceFromArray([][]float32{aexLUT}, [3]int{mgNReg, mgNReg, 1}))

	k_mgBuildFine_async(L0.wx.DevPtr(0), L0.wy.DevPtr(0), L0.wz.DevPtr(0), L0.sig.DevPtr(0),
		g.ms.DevPtr(0), sigmaM.DevPtr(0), regions.Ptr, lut.DevPtr(0),
		L0.n[0], L0.n[1], L0.n[2],
		float32(1/(L0.cell[0]*L0.cell[0])), float32(1/(L0.cell[1]*L0.cell[1])), float32(1/(L0.cell[2]*L0.cell[2])),
		g.pbc, g.voidSig, N, cfg)

	g.buildCoarse()
	return nil
}

// SetOperator installs a fine-level operator directly (used by tests).
// Weights across non-existing faces (free boundaries) must be zero.
func (g *MG) SetOperator(wx, wy, wz, sig *data.Slice) {
	L0 := g.lv[0]
	data.Copy(L0.wx, wx)
	data.Copy(L0.wy, wy)
	data.Copy(L0.wz, wz)
	data.Copy(L0.sig, sig)
	g.sigRef, g.voidSig = 1, 1
	g.buildCoarse()
}

func (g *MG) buildCoarse() {
	for l := 0; l < len(g.lv)-1; l++ {
		L, C := g.lv[l], g.lv[l+1]
		fac := [3]float32{1, 1, 1}
		for d := 0; d < 3; d++ {
			if L.f[d] == 2 {
				fac[d] = float32(g.cfg.CoarseFactor)
			}
		}
		k_mgCoarsen_async(C.wx.DevPtr(0), C.wy.DevPtr(0), C.wz.DevPtr(0), C.sig.DevPtr(0),
			L.wx.DevPtr(0), L.wy.DevPtr(0), L.wz.DevPtr(0), L.sig.DevPtr(0),
			L.n[0], L.n[1], L.n[2], C.n[0], C.n[1], C.n[2],
			L.f[0], L.f[1], L.f[2], fac[0], fac[1], fac[2], C.N, make1DConf(C.N))
	}
	g.buildCoarsest()
}

func mgHost(s *data.Slice, n [3]int) []float32 {
	h := data.NewSlice(1, n)
	data.Copy(h, s)
	return h.Host()[0]
}

// buildCoarsest assembles the coarsest operator densely on the host, inverts it in
// float64 and uploads the inverse. Only done on (re)setup, never inside the V-cycle.
func (g *MG) buildCoarsest() {
	L := g.lv[len(g.lv)-1]
	N := L.N
	n := L.n
	wts := [3][]float32{mgHost(L.wx, n), mgHost(L.wy, n), mgHost(L.wz, n)}
	sig := mgHost(L.sig, n)
	stride := [3]int{1, n[0], n[0] * n[1]}

	a := make([]float64, N*N)
	for iz := 0; iz < n[2]; iz++ {
		for iy := 0; iy < n[1]; iy++ {
			for ix := 0; ix < n[0]; ix++ {
				i := (iz*n[1]+iy)*n[0] + ix
				a[i*N+i] += float64(sig[i])
				idx := [3]int{ix, iy, iz}
				for d := 0; d < 3; d++ {
					if n[d] <= 1 {
						continue
					}
					p := idx[d] + 1
					if p >= n[d] {
						if g.pbc&(1<<uint(d)) == 0 {
							continue
						}
						p = 0
					}
					j := i + (p-idx[d])*stride[d]
					w := float64(wts[d][i])
					a[i*N+i] += w
					a[j*N+j] += w
					a[i*N+j] -= w
					a[j*N+i] -= w
				}
			}
		}
	}
	mgInvertSPD(a, N)
	inv := make([]float32, N*N)
	for i := range a {
		inv[i] = float32(a[i])
	}
	if L.ainv == nil {
		L.ainv = NewSlice(1, [3]int{N, N, 1})
	}
	data.Copy(L.ainv, data.SliceFromArray([][]float32{inv}, [3]int{N, N, 1}))
}

// In-place Gauss-Jordan inversion; no pivoting needed for an SPD matrix.
func mgInvertSPD(a []float64, n int) {
	for k := 0; k < n; k++ {
		piv := a[k*n+k]
		a[k*n+k] = 1
		inv := 1 / piv
		for j := 0; j < n; j++ {
			a[k*n+j] *= inv
		}
		for i := 0; i < n; i++ {
			if i == k {
				continue
			}
			f := a[i*n+k]
			a[i*n+k] = 0
			if f == 0 {
				continue
			}
			for j := 0; j < n; j++ {
				a[i*n+j] -= f * a[k*n+j]
			}
		}
	}
}

// smooth runs the Chebyshev smoother on level L. On return r = b - A x.
// If zeroX, x must be zero on entry and is not read for the initial residual.
func (g *MG) smooth(L *mgLevel, x, b, r, d1, d2 *data.Slice, zeroX bool) {
	lmax := 2.0 // Gershgorin bound for D^-1 A
	lmin := g.cfg.ChebLowFrac * lmax
	theta := 0.5 * (lmax + lmin)
	delta := 0.5 * (lmax - lmin)
	s1 := theta / delta

	cfg := make1DConf(L.N)
	zx := 0
	if zeroX {
		zx = 1
	}
	X, B, R, D1, D2 := mgPtr3(x), mgPtr3(b), mgPtr3(r), mgPtr3(d1), mgPtr3(d2)
	wx, wy, wz, sg := L.wx.DevPtr(0), L.wy.DevPtr(0), L.wz.DevPtr(0), L.sig.DevPtr(0)

	k_mgChebInit_async(R[0], R[1], R[2], D1[0], D1[1], D1[2],
		B[0], B[1], B[2], X[0], X[1], X[2],
		wx, wy, wz, sg,
		L.n[0], L.n[1], L.n[2], g.pbc, float32(1/theta), zx, L.N, cfg)

	rho := 1 / s1
	din, dout := D1, D2
	for k := 0; k < g.cfg.ChebDegree; k++ {
		rhoN := 1 / (2*s1 - rho)
		k_mgChebStep_async(X[0], X[1], X[2], R[0], R[1], R[2],
			din[0], din[1], din[2], dout[0], dout[1], dout[2],
			wx, wy, wz, sg,
			L.n[0], L.n[1], L.n[2], g.pbc,
			float32(rhoN*rho), float32(2*rhoN/delta), L.N, cfg)
		din, dout = dout, din
		rho = rhoN
	}
}

// vcycle approximately solves A x = b on level l (x is overwritten).
func (g *MG) vcycle(l int, x, b *data.Slice) {
	L := g.lv[l]
	if l == len(g.lv)-1 {
		X, B := mgPtr3(x), mgPtr3(b)
		k_mgDenseSolve_async(X[0], X[1], X[2], B[0], B[1], B[2], L.ainv.DevPtr(0), L.N, make1DConf(L.N))
		return
	}
	C := g.lv[l+1]

	r, d1, d2 := L.r, L.d1, L.d2
	if l == 0 && g.pool0 {
		r, d1, d2 = Buffer(3, L.n), Buffer(3, L.n), Buffer(3, L.n)
		defer Recycle(r)
		defer Recycle(d1)
		defer Recycle(d2)
	}
	bc, xc := C.b, C.x

	Zero(x)
	g.smooth(L, x, b, r, d1, d2, true) // pre-smooth, leaves r = b - A x

	R, BC := mgPtr3(r), mgPtr3(bc)
	k_mgRestrict_async(BC[0], BC[1], BC[2], R[0], R[1], R[2],
		L.n[0], L.n[1], L.n[2], C.n[0], C.n[1], C.n[2],
		L.f[0], L.f[1], L.f[2], C.N, make1DConf(C.N))

	g.vcycle(l+1, xc, bc)

	X, XC := mgPtr3(x), mgPtr3(xc)
	k_mgProlong_async(X[0], X[1], X[2], XC[0], XC[1], XC[2],
		L.n[0], L.n[1], L.n[2], C.n[0], C.n[1], C.n[2],
		L.f[0], L.f[1], L.f[2], L.N, make1DConf(L.N))

	g.smooth(L, x, b, r, d1, d2, false) // post-smooth
}

// VCycle sets x ~ A^-1 b with one V-cycle (raw scalar operator, no Ms scaling or projection).
func (g *MG) VCycle(x, b *data.Slice) {
	g.vcycle(0, x, b)
}

// Residual sets r = b - A x on the fine level (raw scalar operator).
func (g *MG) Residual(r, b, x *data.Slice) {
	L := g.lv[0]
	R, B, X := mgPtr3(r), mgPtr3(b), mgPtr3(x)
	k_mgResidual_async(R[0], R[1], R[2], B[0], B[1], B[2], X[0], X[1], X[2],
		L.wx.DevPtr(0), L.wy.DevPtr(0), L.wz.DevPtr(0), L.sig.DevPtr(0),
		L.n[0], L.n[1], L.n[2], g.pbc, L.N, make1DConf(L.N))
}

// Apply computes dst = Proj_m( P tau ), the preconditioned, tangent search direction.
// tau must be the (tangent) torque. dst and tau must be different slices.
func (g *MG) Apply(dst, tau, m *data.Slice) {
	L := g.lv[0]
	N := L.N
	cfg := make1DConf(N)

	b, x := L.b, L.x
	if g.pool0 {
		b, x = Buffer(3, g.size), Buffer(3, g.size)
		defer Recycle(b)
		defer Recycle(x)
	}

	B, T := mgPtr3(b), mgPtr3(tau)
	k_mgRhs_async(B[0], B[1], B[2], T[0], T[1], T[2], g.ms.DevPtr(0), g.sigRef, N, cfg)

	g.vcycle(0, x, b)

	P, X, M := mgPtr3(dst), mgPtr3(x), mgPtr3(m)
	k_mgFinish_async(P[0], P[1], P[2], X[0], X[1], X[2], M[0], M[1], M[2], g.ms.DevPtr(0), N, cfg)
}

// Free releases all persistent GPU memory.
func (g *MG) Free() {
	for _, L := range g.lv {
		for _, s := range []*data.Slice{L.wx, L.wy, L.wz, L.sig, L.ainv, L.x, L.b, L.r, L.d1, L.d2} {
			if s != nil {
				s.Free()
			}
		}
		L.wx, L.wy, L.wz, L.sig, L.ainv = nil, nil, nil, nil, nil
		L.x, L.b, L.r, L.d1, L.d2 = nil, nil, nil, nil, nil
	}
	if g.ms != nil {
		g.ms.Free()
		g.ms = nil
	}
}
