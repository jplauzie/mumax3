package engine

// Preconditioner for Minimize: point Jacobi (default) or block Jacobi.
//
// Each enabled term adds its self-coupling stiffness d_i [Tesla] (= -dB_i/dm_i) to a
// scalar field d. Then
//   point Jacobi (MinimizerPrecondBlock = 0):  P = dmin/d_i                 (per cell)
//   block Jacobi (MinimizerPrecondBlock = b):  P = dmin * K_b^-1,
// where K_b is the stiffness matrix restricted to b x b (x b) tiles: it keeps the exchange
// coupling between cells inside a tile (solved exactly with a banded Cholesky factorization)
// and drops the coupling between tiles. b = 1 is point Jacobi, computed through the block code.
//
// Inside a tile the cells are ordered with the thinnest axis fastest, which minimizes the
// bandwidth of the tile matrix (e.g. 8x8x4: bandwidth 32 instead of 64).
//
// With MinimizerPrecondOverlap = true a second tiling, shifted by half a tile along every axis that has
// several tiles, is added and the two preconditioners are averaged (additive Schwarz): every cell then
// belongs to two blocks with different neighbours, which couples the tiles.
//
// With MinimizerPrecondCache = true the factorization is kept between Minimize() calls and
// reused as long as the stiffness field, the exchange table, the mesh and the settings are unchanged.

import (
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/mag"
	"github.com/mumax/3/util"
)

const precondMaxTile = 4096 // max cells per tile (sanity limit)

var (
	PrecondExchange    = true  // include exchange self-stiffness
	PrecondDemag       = true  // include demag self-stiffness (mu0*Ms/3)
	PrecondAnis        = true  // include anisotropy-field stiffness scale (uniaxial + cubic)
	PrecondBlock       = 0     // 0: point Jacobi; b>=1: block Jacobi with b x b (x b) tiles
	PrecondShift       = 1e-3  // relative diagonal shift of the block matrices (regularizes isolated blocks)
	PrecondCache       = false // keep the block factorization between Minimize() calls (block Jacobi only)
	PrecondOverlap     = false // add a second, shifted tiling and average the two preconditioners (block Jacobi only)
	PrecondTensor      = false // per-component stiffness: demag self-term with its axis-dependent factors (needs block >= 1)
	PrecondForceTensor = false // debug: use the per-component (ncf=3) code path with kd = 0 (must equal ncf=1)

	precondCache *precond // the cached preconditioner, if any
)

func init() {
	DeclVar("MinimizerPrecondExchange", &PrecondExchange, "Include exchange term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondAnis", &PrecondAnis, "Include anisotropy term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondDemag", &PrecondDemag, "Include demag self-term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondBlock", &PrecondBlock, "Minimize preconditioner block size: 0 = point Jacobi, b>=1 = block Jacobi with b x b (x b) tiles (default 0)")
	DeclVar("MinimizerPrecondShift", &PrecondShift, "Relative diagonal shift of the block Jacobi matrices (default 1e-3)")
	DeclVar("MinimizerPrecondCache", &PrecondCache, "Reuse the block Jacobi factorization between Minimize() calls while the stiffness field, exchange table and mesh are unchanged (default false)")
	DeclVar("MinimizerPrecondTensor", &PrecondTensor, "Use the per-component demag self-term mu0*Ms*N_cc in the Minimize preconditioner instead of its scalar average (block Jacobi; uses b=1 if MinimizerPrecondBlock=0). No effect for cubic cells. Default false")
	DeclVar("MinimizerPrecondForceTensor", &PrecondForceTensor, "Debug: use the per-component kernels with zero tensor correction; must reproduce the scalar preconditioner. Needs block >= 1 (uses 1 if 0)")
	DeclVar("MinimizerPrecondOverlap", &PrecondOverlap, "Block Jacobi with two overlapping tilings (the second shifted by half a tile) averaged, which couples neighbouring tiles; costs two solves per application (default false)")
	DeclFunc("MinimizerPrecondReset", ResetPrecondCache, "Discard the cached block Jacobi factorization")
	DeclFunc("MinimizerPrecondSelfTest", PrecondSelfTest, "Self-test of the block Jacobi preconditioner: returns the relative error of P(P^-1 s) - s for a random field s (expect ~1e-6..1e-5). Needs MinimizerPrecondBlock >= 1.")
	DeclFunc("MinimizerPrecondCompareTest", PrecondCompareTest, "Debug: builds the scalar (ncf=1) and per-component (ncf=3, kd=0) block-1 preconditioners and prints how much apply/applyInv differ on the same random fields; also checks that the ncf=3 apply is deterministic")
	DeclFunc("MinimizerPerturb", PerturbM, "Diagnostic: add Gaussian noise of standard deviation eps (per component) to the magnetization and renormalize")
	DeclFunc("MinimizerPrecondSymTest", PrecondSymTest, "Checks that Ms*K is symmetric and prints Rayleigh quotients of K (Euclidean and Ms-weighted)")
}

// One tiling of the grid: tile origins are shifted by off cells along each axis; nTiles tiles per axis.
type tiling struct {
	L      *data.Slice // banded Cholesky factors of all tile systems of this tiling
	nTiles [3]int
	off    [3]int
}

// Everything the minimizer needs to apply the preconditioner during one Minimize() call.
type precond struct {
	block int // 0: point Jacobi (p, pinv); >0: block Jacobi

	// point Jacobi
	p, pinv *data.Slice

	// block Jacobi
	d, scratch   *data.Slice    // stiffness field [T]; solve scratch
	til          []tiling       // 1 tiling, or 2 with overlap: P = (P_A + P_B)/2, P^-1 ~ (K_A + K_B)/2
	tmp          [2]*data.Slice // work space to combine the two tilings
	ms           cuda.MSlice
	hasMs        bool
	aex          cuda.SymmLUT
	reg          *cuda.Bytes
	mesh         *data.Mesh
	tile         [3]int // tile size (the same for all tilings)
	perm, bw     int
	ncf          int        // factorizations per tile: 1 (isotropic) or 3 (per component)
	kd           [3]float32 // extra diagonal per unit Ms for each component (tensor mode)
	scale, shift float32

	// what the factorization was built from (cache validation)
	size [3]int
	cell [3]float64
	lex  [NREGION * (NREGION + 1) / 2]float32
}

// dst = P_k src for tiling k (one block-Jacobi preconditioner). The per-component variant (ncf=3) is not projected.
func (pc *precond) solveTiling(k int, dst, src, m *data.Slice, project bool) {
	t := pc.til[k]
	if pc.ncf == 3 {
		cuda.PrecondBlockSolve3(dst, src, t.L, pc.scratch, m, pc.ms, pc.mesh, pc.tile, pc.perm, pc.bw, t.nTiles, t.off, pc.scale)
		return
	}
	cuda.PrecondBlockSolve(dst, src, t.L, pc.scratch, m, pc.ms, pc.mesh, pc.tile, pc.perm, pc.bw, t.nTiles, t.off, pc.scale, project)
}

// dst = K_k src for tiling k: the tile-restricted stiffness, the exact inverse of solveTiling.
func (pc *precond) matvecTiling(k int, dst, src, m *data.Slice) {
	t := pc.til[k]
	cuda.PrecondBlockMatVec(dst, src, pc.d, m, pc.ms, pc.aex, pc.reg, pc.mesh, pc.tile, t.off, 1/pc.scale, pc.shift, pc.kd)
}

// dst = P src. If project, the result is made perpendicular to m (point Jacobi with a scalar P is already
// tangent). With two tilings P = (P_A + P_B)/2. dst and src must be different slices.
func (pc *precond) apply(dst, src, m *data.Slice, project bool) {
	if pc.block == 0 {
		cuda.ScaleVec(dst, src, pc.p)
		return
	}
	if len(pc.til) == 1 {
		pc.solveTiling(0, dst, src, m, project)
	} else {
		pc.solveTiling(0, pc.tmp[0], src, m, project)
		pc.solveTiling(1, pc.tmp[1], src, m, project)
		cuda.Madd2(dst, pc.tmp[0], pc.tmp[1], 0.5, 0.5)
	}
	if pc.ncf == 3 && project {
		cuda.PrecondTangent(dst, m)
	}
}

// dst = P^-1 src. With two tilings the inverse of the averaged preconditioner is not available, so the
// arithmetic mean (K_A + K_B)/2 of the two tile stiffnesses is used (exact if they are equal).
// dst and src must be different slices.
func (pc *precond) applyInv(dst, src, m *data.Slice) {
	if pc.block == 0 {
		cuda.ScaleVec(dst, src, pc.pinv)
		return
	}
	if len(pc.til) == 1 {
		pc.matvecTiling(0, dst, src, m)
		return
	}
	pc.matvecTiling(0, pc.tmp[0], src, m)
	pc.matvecTiling(1, pc.tmp[1], src, m)
	cuda.Madd2(dst, pc.tmp[0], pc.tmp[1], 0.5, 0.5)
}

// dst = (Pi P Pi)^-1 src on the tangent space of m: the exact inverse of the operator that produces the
// search direction (project(P k)). Solved by preconditioned CG on that operator, with the arithmetic mean
// (K_A+K_B)/2 (applyInv, i.e. the approximation that used to be used for P^-1) as the preconditioner. That is
// close to P^-1, so a few iterations suffice. The operator is self-adjoint in the Ms-weighted inner product,
// which CG uses. Returns the final relative residual. dst and src must be different slices.
func (pc *precond) applyInvExact(dst, src, m *data.Slice, iters int) float64 {
	if pc.block == 0 {
		cuda.ScaleVec(dst, src, pc.pinv)
		cuda.PrecondTangent(dst, m)
		return 0
	}
	size := dst.Size()
	r, z, p, q, wd := cuda.Buffer(3, size), cuda.Buffer(3, size), cuda.Buffer(3, size), cuda.Buffer(3, size), cuda.Buffer(3, size)
	defer cuda.Recycle(r)
	defer cuda.Recycle(z)
	defer cuda.Recycle(p)
	defer cuda.Recycle(q)
	defer cuda.Recycle(wd)
	wdot := func(a, b *data.Slice) float64 {
		cuda.PrecondMsMul(wd, a, pc.ms)
		return float64(cuda.Dot(wd, b))
	}

	data.Copy(r, src)
	cuda.PrecondTangent(r, m) // r = Pi src (x0 = 0)
	cuda.Madd2(dst, r, r, 0, 0)
	rr0 := wdot(r, r)
	if !(rr0 > 0) {
		return 0
	}
	pc.applyInv(z, r, m)
	cuda.PrecondTangent(z, m)
	data.Copy(p, z)
	rz := wdot(r, z)
	rel := 1.0
	for it := 0; it < iters; it++ {
		pc.apply(q, p, m, true) // A p = Pi P p
		pq := wdot(p, q)
		if !(pq > 0) {
			break
		}
		alpha := float32(rz / pq)
		cuda.Madd2(dst, dst, p, 1, alpha)
		cuda.Madd2(r, r, q, 1, -alpha)
		rel = math.Sqrt(wdot(r, r) / rr0)
		if rel < 1e-4 {
			break
		}
		pc.applyInv(z, r, m)
		cuda.PrecondTangent(z, m)
		rzNew := wdot(r, z)
		beta := float32(rzNew / rz)
		rz = rzNew
		cuda.Madd2(p, z, p, 1, beta)
	}
	return rel
}

func (pc *precond) free() {
	if pc.p != nil {
		pc.p.Free()
		pc.p = nil
	}
	if pc.pinv != nil {
		pc.pinv.Free()
		pc.pinv = nil
	}
	for i := range pc.til {
		if pc.til[i].L != nil {
			pc.til[i].L.Free()
			pc.til[i].L = nil
		}
	}
	for i := range pc.tmp {
		if pc.tmp[i] != nil {
			pc.tmp[i].Free()
			pc.tmp[i] = nil
		}
	}
	if pc.scratch != nil {
		pc.scratch.Free()
		pc.scratch = nil
	}
	if pc.d != nil {
		cuda.Recycle(pc.d)
		pc.d = nil
	}
	if pc.hasMs {
		pc.ms.Recycle()
		pc.hasMs = false
	}
}

// Called by Minimize() when it is done with pc: frees it unless it is the cached one.
func releasePrecond(pc *precond) {
	if pc != nil && pc != precondCache {
		pc.free()
	}
}

// Discards the cached factorization (it is also rebuilt automatically when it no longer matches).
func ResetPrecondCache() {
	if precondCache != nil {
		precondCache.free()
		precondCache = nil
	}
}

// Is the cached factorization still valid for the freshly computed stiffness field d?
// The check is exact: same settings, mesh and exchange table, and bitwise-equal d.
func (pc *precond) matches(d *data.Slice, block, ncf, ntil int, kd [3]float32, size [3]int, mesh *data.Mesh) bool {
	if pc.block != block || pc.ncf != ncf || len(pc.til) != ntil || pc.kd != kd || pc.size != size || pc.shift != float32(PrecondShift) {
		return false
	}
	if pc.cell != mesh.CellSize() || pc.lex != lex2.lut {
		return false
	}
	tmp := cuda.Buffer(1, size)
	defer cuda.Recycle(tmp)
	cuda.Madd2(tmp, d, pc.d, 1, -1)
	return cuda.MaxAbs(tmp) == 0
}

func precondMin(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// Number of tiles per axis when the tile origins are shifted by off cells.
func tilingCounts(N, tile, off [3]int) (nt [3]int) {
	for i := 0; i < 3; i++ {
		nt[i] = (N[i] + off[i] + tile[i] - 1) / tile[i]
	}
	return
}

// Tile layout: tiles of up to b cells per axis (a single layer in 2D), tile counts per axis,
// the axis order inside a tile (perm: 2 bits per axis, fastest first, 0=x 1=y 2=z; thinnest
// axis fastest) and the resulting half-bandwidth of the tile matrices.
func blockLayout(b int, N [3]int) (tile, nTiles [3]int, perm, bw int) {
	for i := 0; i < 3; i++ {
		tile[i] = precondMin(b, N[i])
	}
	if N[2] == 1 {
		tile[2] = 1
	}
	for i := 0; i < 3; i++ {
		nTiles[i] = (N[i] + tile[i] - 1) / tile[i]
	}
	axes := []int{0, 1, 2}
	sort.SliceStable(axes, func(i, j int) bool { return tile[axes[i]] < tile[axes[j]] })
	perm = axes[0] | axes[1]<<2 | axes[2]<<4
	stride := 1
	for _, a := range axes {
		if tile[a] > 1 {
			bw = stride // neighbours along this axis are `stride` apart in the linear index
		}
		stride *= tile[a]
	}
	return
}

func buildPrecond(size [3]int) *precond {
	m := M.Buffer()
	mesh := M.Mesh()

	if !PrecondCache {
		ResetPrecondCache()
	}

	d := cuda.Buffer(1, size)
	cuda.Memset(d, 0)
	Ms := Msat.MSlice()

	if PrecondExchange {
		cuda.AddPrecondExchange(d, m, lex2.Gpu(), Ms, regions.Gpu(), mesh)
	}
	if PrecondDemag && EnableDemag {
		cuda.AddPrecondDemag(d, m, Ms, float32(mag.Mu0/3))
	}
	if PrecondAnis && (Ku1.nonZero() || Ku2.nonZero() || Kc1.nonZero() || Kc2.nonZero() || Kc3.nonZero()) {
		ku1 := Ku1.MSlice()
		defer ku1.Recycle()
		ku2 := Ku2.MSlice()
		defer ku2.Recycle()
		kc1 := Kc1.MSlice()
		defer kc1.Recycle()
		kc2 := Kc2.MSlice()
		defer kc2.Recycle()
		kc3 := Kc3.MSlice()
		defer kc3.Recycle()
		cuda.AddPrecondAnisotropy(d, m, Ms, ku1, ku2, kc1, kc2, kc3)
	}

	block := PrecondBlock
	if block > 0 && !PrecondExchange {
		util.Log("precond: block Jacobi needs the exchange term (MinimizerPrecondExchange=true); using point Jacobi instead")
		block = 0
	}

	// per-component (tensor) stiffness: demag self-term mu0*Ms*N_cc instead of its scalar average mu0*Ms/3.
	// kd[c] is the difference, so the sum over components of the extra diagonal is zero.
	ncf := 1
	var kd [3]float32
	if PrecondForceTensor && PrecondExchange {
		// debug: per-component code path with kd = 0, must reproduce the scalar (ncf=1) preconditioner
		ncf = 3
		if block == 0 {
			block = 1
		}
	} else if PrecondTensor && PrecondExchange {
		if !(PrecondDemag && EnableDemag) {
			util.Log("precond: MinimizerPrecondTensor only affects the demag term, which is off; ignoring it")
		} else if nx, ny, nz, ok := demagSelfFactors(mesh.CellSize()[0], mesh.CellSize()[1], mesh.CellSize()[2]); !ok {
			util.Log("precond: could not compute the self demag factors; ignoring MinimizerPrecondTensor")
		} else if math.Max(math.Abs(nx-1.0/3), math.Max(math.Abs(ny-1.0/3), math.Abs(nz-1.0/3))) < 1e-4 {
			if MinimizeVerbose {
				util.Log("precond: cells are cubic, the tensor option has no effect")
			}
		} else {
			ncf = 3
			kd = [3]float32{float32(mag.Mu0 * (nx - 1.0/3)), float32(mag.Mu0 * (ny - 1.0/3)), float32(mag.Mu0 * (nz - 1.0/3))}
			if block == 0 {
				block = 1 // point Jacobi through the block code
			}
		}
	}

	if MinimizeVerbose && ncf == 3 {
		util.Log(fmt.Sprintf("precond: per-component mode ncf=3: kd=%v T per unit Ms, force-tensor=%v tensor=%v (kd = 0 means this is the scalar preconditioner)", kd, PrecondForceTensor, PrecondTensor))
	}

	// tilings: tiles of up to `block` cells per axis. With overlap a second tiling, shifted by half a tile along
	// every axis that has several tiles (a tile spanning a whole axis has no boundary to move), is added.
	var tile [3]int
	var perm, bw int
	var offB [3]int
	ntil := 1
	if block > 0 {
		var nTiles0 [3]int
		tile, nTiles0, perm, bw = blockLayout(block, size)
		if PrecondOverlap {
			for a := 0; a < 3; a++ {
				if tile[a] > 1 && nTiles0[a] > 1 {
					offB[a] = tile[a] / 2
				}
			}
			if offB != ([3]int{}) {
				ntil = 2
			} else if MinimizeVerbose {
				util.Log("precond: overlap requested but there is no axis to shift (tiles of one cell, or one tile along every axis)")
			}
		}
	}

	// cache hit: keep the factorization, refresh the handles that may have moved
	if PrecondCache && block > 0 && precondCache != nil && precondCache.matches(d, block, ncf, ntil, kd, size, mesh) {
		pc := precondCache
		cuda.Recycle(d)
		pc.ms.Recycle()
		pc.ms = Ms
		pc.aex = lex2.Gpu()
		pc.reg = regions.Gpu()
		pc.mesh = mesh
		if MinimizeVerbose {
			util.Log("precond: cache hit, factorization reused")
		}
		return pc
	}
	ResetPrecondCache()

	// smallest positive stiffness, used to normalize (one device->host copy)
	dmin, dmax := float32(0), float32(0)
	npos, nvar := 0, 0
	dh := d.HostCopy().Host()[0]
	for _, v := range dh {
		if v > 0 {
			npos++
			if dmin == 0 || v < dmin {
				dmin = v
			}
			if v > dmax {
				dmax = v
			}
		}
	}
	for _, v := range dh {
		if v > 0 && v > dmin*1.0001 {
			nvar++ // cells whose P (point Jacobi) differs from 1
		}
	}
	if MinimizeVerbose {
		util.Log(fmt.Sprintf("precond: exch=%v demag=%v anis=%v | cells with d>0: %d/%d, dmin=%g T, dmax=%g T, cells with P<1: %d",
			PrecondExchange, PrecondDemag, PrecondAnis, npos, len(dh), dmin, dmax, nvar))
	}

	pc := &precond{}

	// no stiffness anywhere: neutral preconditioner P = 1
	if dmin == 0 {
		pc.p = cuda.NewSlice(1, size)
		pc.pinv = cuda.NewSlice(1, size)
		cuda.Memset(pc.p, 1)
		cuda.Memset(pc.pinv, 1)
		cuda.Recycle(d)
		Ms.Recycle()
		return pc
	}

	// point Jacobi
	if block == 0 {
		pc.p = cuda.NewSlice(1, size)
		pc.pinv = cuda.NewSlice(1, size)
		cuda.PrecondFinalize(pc.p, pc.pinv, d, dmin)
		cuda.Recycle(d)
		Ms.Recycle()
		return pc
	}

	// block Jacobi: one factorization per tiling and tile system
	n := tile[0] * tile[1] * tile[2]
	if n > precondMaxTile {
		util.Fatal(fmt.Sprintf("MinimizerPrecondBlock=%d: tile has %d cells, max is %d", block, n, precondMaxTile))
	}
	offs := [][3]int{{0, 0, 0}}
	if ntil == 2 {
		offs = append(offs, offB)
	}
	var tilings []tiling
	nLtot, nTmax, nSys := 0, 0, 0
	for _, o := range offs {
		nt := tilingCounts(size, tile, o)
		tilings = append(tilings, tiling{nTiles: nt, off: o})
		nT := nt[0] * nt[1] * nt[2]
		nLtot += nT * n * (bw + 1) * ncf
		nSys += nT * ncf
		if nT > nTmax {
			nTmax = nT
		}
	}
	if float64(nLtot)*4 > 4e9 {
		util.Fatal(fmt.Sprintf("MinimizerPrecondBlock=%d: factor storage would be %.1f GB", block, float64(nLtot)*4/1e9))
	}

	pc.block = block
	pc.ncf, pc.kd = ncf, kd
	pc.d = d
	pc.ms, pc.hasMs = Ms, true
	pc.aex = lex2.Gpu()
	pc.reg = regions.Gpu()
	pc.mesh = mesh
	pc.tile, pc.perm, pc.bw = tile, perm, bw
	pc.scale = dmin
	pc.shift = float32(PrecondShift)
	pc.size = size
	pc.cell = mesh.CellSize()
	pc.lex = lex2.lut
	pc.til = tilings
	pc.scratch = cuda.NewSlice(1, [3]int{3 * n * nTmax, 1, 1})
	if ntil == 2 {
		pc.tmp[0] = cuda.NewSlice(3, size)
		pc.tmp[1] = cuda.NewSlice(3, size)
	}

	// pivot statistics: {systems with clamped pivot, clamped pivots, smallest relative pivot}
	stats := cuda.NewSlice(1, [3]int{3, 1, 1})
	hs := data.NewSlice(1, [3]int{3, 1, 1})
	hv := hs.Host()[0]
	hv[0], hv[1], hv[2] = 0, 0, 3e38
	data.Copy(stats, hs)

	for k := range pc.til {
		t := &pc.til[k]
		nT := t.nTiles[0] * t.nTiles[1] * t.nTiles[2]
		t.L = cuda.NewSlice(1, [3]int{nT * n * (bw + 1) * ncf, 1, 1})
		cuda.PrecondBlockFactor(t.L, d, m, Ms, pc.aex, pc.reg, mesh, tile, perm, bw, t.nTiles, t.off, pc.shift, kd, ncf, stats)
	}

	st := stats.HostCopy().Host()[0]
	stats.Free()
	if st[0] > 0 {
		util.Log(fmt.Sprintf("precond: WARNING: %d of %d tile systems are not positive definite (%d pivots clamped); block Jacobi may be ineffective there. Try a smaller MinimizerPrecondBlock or a larger MinimizerPrecondShift",
			int(st[0]), nSys, int(st[1])))
	}
	minRel := float64(st[2])

	if PrecondCache {
		precondCache = pc
	}

	if MinimizeVerbose {
		order := "xyz"
		util.Log(fmt.Sprintf("precond: block=%d tile=%v order=%c%c%c bw=%d tilings=%d offsets=%v systems=%d (%d per tile) factor storage=%.1f MB, smallest relative pivot=%.2e",
			block, tile, order[perm&3], order[(perm>>2)&3], order[(perm>>4)&3], bw, len(offs), offs, nSys, ncf, float64(nLtot)*4/1e6, minRel))
	}
	return pc
}

// Self-test: builds the preconditioner for the current state and, for every tiling, checks that the banded
// solve inverts the tile stencil on a random field. The two use independent kernels, so a bug in the
// factorization or solve (or a warp synchronization problem) shows up as a large or erratic error.
// Returns the largest max|P_k(P_k^-1 s) - s| / max|s|, or -1 if block Jacobi is off.
func PrecondSelfTest() float64 {
	if PrecondBlock <= 0 && !PrecondTensor && !PrecondForceTensor {
		util.Log("MinimizerPrecondSelfTest: set MinimizerPrecondBlock >= 1 first")
		return -1
	}
	size := M.Buffer().Size()
	m := M.Buffer()
	pc := buildPrecond(size)
	defer releasePrecond(pc)
	if pc.block == 0 {
		util.Log("MinimizerPrecondSelfTest: block Jacobi is not active (needs MinimizerPrecondExchange=true)")
		return -1
	}

	h := data.NewSlice(3, size)
	hv := h.Host()
	for c := 0; c < 3; c++ {
		for i := range hv[c] {
			hv[c][i] = float32(rand.Float64()*2 - 1)
		}
	}
	s := cuda.NewSlice(3, size)
	defer s.Free()
	data.Copy(s, h)

	tmp := cuda.Buffer(3, size)
	defer cuda.Recycle(tmp)
	out := cuda.Buffer(3, size)
	defer cuda.Recycle(out)

	worst := 0.0
	for k := range pc.til {
		pc.matvecTiling(k, tmp, s, m)
		pc.solveTiling(k, out, tmp, m, false)
		cuda.Madd2(tmp, out, s, 1, -1)
		rel := float64(cuda.MaxVecNorm(tmp) / cuda.MaxVecNorm(s))
		util.Log(fmt.Sprintf("precond self-test: block=%d tile=%v bw=%d systems/tile=%d tiling %d offset %v: relative error %g",
			pc.block, pc.tile, pc.bw, pc.ncf, k, pc.til[k].off, rel))
		if rel > worst {
			worst = rel
		}
	}
	return worst
}

// Diagnostic: adds Gaussian noise with standard deviation eps (per component) to every non-empty cell of the
// magnetization and renormalizes. Used to test whether a stalled state is held by a lack of stiff-mode content.
func PerturbM(eps float64) {
	m := M.Buffer()
	h := m.HostCopy()
	hv := h.Host()
	for i := range hv[0] {
		x, y, z := float64(hv[0][i]), float64(hv[1][i]), float64(hv[2][i])
		if x == 0 && y == 0 && z == 0 {
			continue
		}
		x += eps * rand.NormFloat64()
		y += eps * rand.NormFloat64()
		z += eps * rand.NormFloat64()
		n := math.Sqrt(x*x + y*y + z*z)
		hv[0][i], hv[1][i], hv[2][i] = float32(x/n), float32(y/n), float32(z/n)
	}
	data.Copy(m, h)
}

// Symmetry test of the tile stiffness K: Ms*K must be symmetric, i.e. <b, Ms K a> == <a, Ms K b>.
// Also prints the Rayleigh quotients <a,Ka>/<a,a> (Euclidean) and <a,Ms K a>/<a,Ms a> (Ms-weighted).
// The weighted one must be > 0; the Euclidean one can go negative when Ms varies (block > 1), which
// would confirm that the unweighted BB dot products are inconsistent with P^-1 = K.
// Run it several times: it uses fresh random vectors on every call.
func PrecondSymTest() {
	if PrecondBlock <= 0 && !PrecondTensor && !PrecondForceTensor {
		util.Log("MinimizerPrecondSymTest: set MinimizerPrecondBlock >= 1 first")
		return
	}
	size := M.Buffer().Size()
	m := M.Buffer()
	pc := buildPrecond(size)
	defer releasePrecond(pc)
	if pc.block == 0 {
		util.Log("MinimizerPrecondSymTest: block Jacobi is not active (needs MinimizerPrecondExchange=true)")
		return
	}

	rnd := func() *data.Slice {
		h := data.NewSlice(3, size)
		hv := h.Host()
		for c := 0; c < 3; c++ {
			for i := range hv[c] {
				hv[c][i] = float32(rand.Float64()*2 - 1)
			}
		}
		s := cuda.NewSlice(3, size)
		data.Copy(s, h)
		return s
	}
	a, b := rnd(), rnd()
	defer a.Free()
	defer b.Free()
	ka, kb := cuda.Buffer(3, size), cuda.Buffer(3, size)
	w1, w2, wa := cuda.Buffer(3, size), cuda.Buffer(3, size), cuda.Buffer(3, size)
	defer cuda.Recycle(ka)
	defer cuda.Recycle(kb)
	defer cuda.Recycle(w1)
	defer cuda.Recycle(w2)
	defer cuda.Recycle(wa)

	for k := range pc.til {
		pc.matvecTiling(k, ka, a, m)
		pc.matvecTiling(k, kb, b, m)
		cuda.PrecondMsMul(w1, ka, pc.ms) // Ms K a
		cuda.PrecondMsMul(w2, kb, pc.ms) // Ms K b
		lhs := cuda.Dot(w1, b)           // <b, Ms K a>
		rhs := cuda.Dot(a, w2)           // <a, Ms K b>
		cuda.PrecondMsMul(wa, a, pc.ms)
		rqW := cuda.Dot(w1, a) / cuda.Dot(wa, a) // Ms-weighted Rayleigh quotient
		rqE := cuda.Dot(ka, a) / cuda.Dot(a, a)  // Euclidean Rayleigh quotient
		util.Log(fmt.Sprintf("symtest tiling %d: <b,MsKa>=%g <a,MsKb>=%g (should agree) | Rayleigh Ms-weighted=%g Euclid=%g (should both be >0)",
			k, lhs, rhs, rqW, rqE))
	}
}

// Compares the scalar block-Jacobi preconditioner (ncf=1) with the per-component one with kd = 0 (ncf=3),
// which must be the same operator. Uses the current block size (1 if it is 0), no overlap, no tensor, no cache.
// Prints max|P1 v - P3 v| / max|P1 v| for a random field (project=false), for a random tangent field
// (project=true), for P^-1, and the difference between two successive ncf=3 applications (determinism).
func PrecondCompareTest() {
	prevForce, prevTensor, prevBlock, prevOverlap, prevCache := PrecondForceTensor, PrecondTensor, PrecondBlock, PrecondOverlap, PrecondCache
	defer func() {
		PrecondForceTensor, PrecondTensor, PrecondBlock, PrecondOverlap, PrecondCache = prevForce, prevTensor, prevBlock, prevOverlap, prevCache
	}()
	PrecondTensor, PrecondOverlap, PrecondCache = false, false, false
	if PrecondBlock <= 0 {
		PrecondBlock = 1
	}
	size := M.Buffer().Size()
	m := M.Buffer()

	PrecondForceTensor = false
	pa := buildPrecond(size)
	defer releasePrecond(pa)
	PrecondForceTensor = true
	pb := buildPrecond(size)
	defer releasePrecond(pb)
	if pa.block == 0 || pb.block == 0 || pa.ncf != 1 || pb.ncf != 3 {
		util.Log(fmt.Sprintf("MinimizerPrecondCompareTest: unexpected setup (block %d/%d, ncf %d/%d); needs MinimizerPrecondExchange=true", pa.block, pb.block, pa.ncf, pb.ncf))
		return
	}

	rnd := func() *data.Slice {
		h := data.NewSlice(3, size)
		hv := h.Host()
		for c := 0; c < 3; c++ {
			for i := range hv[c] {
				hv[c][i] = float32(rand.Float64()*2 - 1)
			}
		}
		s := cuda.NewSlice(3, size)
		data.Copy(s, h)
		return s
	}
	s := rnd()
	defer s.Free()
	t := rnd() // made tangent to m below
	defer t.Free()
	cuda.PrecondTangent(t, m)

	o1, o2, o3, df := cuda.Buffer(3, size), cuda.Buffer(3, size), cuda.Buffer(3, size), cuda.Buffer(3, size)
	defer cuda.Recycle(o1)
	defer cuda.Recycle(o2)
	defer cuda.Recycle(o3)
	defer cuda.Recycle(df)

	rel := func(a, b *data.Slice) float64 {
		cuda.Madd2(df, a, b, 1, -1)
		return float64(cuda.MaxVecNorm(df) / cuda.MaxVecNorm(a))
	}

	pa.apply(o1, s, m, false)
	pb.apply(o2, s, m, false)
	pb.apply(o3, s, m, false)
	r1 := rel(o1, o2)
	rdet := rel(o2, o3)

	pa.apply(o1, t, m, true)
	pb.apply(o2, t, m, true)
	r2 := rel(o1, o2)

	pa.applyInv(o1, s, m)
	pb.applyInv(o2, s, m)
	r3 := rel(o1, o2)

	util.Log(fmt.Sprintf("precond compare (block=%d): apply random: %g | apply tangent projected: %g | applyInv: %g | ncf=3 apply run twice: %g (all should be ~1e-7 or smaller)",
		PrecondBlock, r1, r2, r3, rdet))
}

// Demag factor along c of a rectangular box with half-dimensions a x b x c (Aharoni, J. Appl. Phys. 83, 3432
// (1998)), with the logarithms written in a form that avoids cancellation for elongated boxes.
func aharoniF(a, b, c float64) float64 {
	s := math.Sqrt(a*a + b*b + c*c)
	rab := math.Sqrt(a*a + b*b)
	rbc := math.Sqrt(b*b + c*c)
	rac := math.Sqrt(a*a + c*c)
	t := (b*b-c*c)/(2*b*c)*(math.Log(b*b+c*c)-2*math.Log(s+a)) +
		(a*a-c*c)/(2*a*c)*(math.Log(a*a+c*c)-2*math.Log(s+b)) +
		b/(2*c)*(2*math.Log(rab+a)-2*math.Log(b)) +
		a/(2*c)*(2*math.Log(rab+b)-2*math.Log(a)) +
		c/(2*a)*(2*math.Log(c)-2*math.Log(rbc+b)) +
		c/(2*b)*(2*math.Log(c)-2*math.Log(rac+a)) +
		2*math.Atan(a*b/(c*s)) +
		(a*a*a+b*b*b-2*c*c*c)/(3*a*b*c) +
		(a*a+b*b-2*c*c)/(3*a*b*c)*s +
		c/(a*b)*(rac+rbc) -
		(rab*rab*rab+rbc*rbc*rbc+rac*rac*rac)/(3*a*b*c)
	return t / math.Pi
}

// Self-demag factors (Nx, Ny, Nz) of a cell of size dx x dy x dz. ok is false if the result fails the sum rule
// Nx+Ny+Nz = 1 (which would mean something is wrong with the cell size or the formula).
func demagSelfFactors(dx, dy, dz float64) (nx, ny, nz float64, ok bool) {
	a, b, c := dx/2, dy/2, dz/2
	if !(a > 0 && b > 0 && c > 0) {
		return 0, 0, 0, false
	}
	nx = aharoniF(b, c, a)
	ny = aharoniF(a, c, b)
	nz = aharoniF(a, b, c)
	ok = math.Abs(nx+ny+nz-1) < 1e-6 && nx >= 0 && ny >= 0 && nz >= 0
	return
}
