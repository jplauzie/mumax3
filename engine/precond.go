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
// With MinimizerPrecondCache = true the factorization is kept between Minimize() calls and
// reused as long as the stiffness field, the exchange table, the mesh and the settings are unchanged.

import (
	"fmt"
	"math/rand"
	"sort"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/mag"
	"github.com/mumax/3/util"
)

const precondMaxTile = 4096 // max cells per tile (sanity limit)

var (
	PrecondExchange = true // include exchange self-stiffness
	PrecondDemag    = true // include demag self-stiffness (mu0*Ms/3)
	PrecondAnis     = true // include anisotropy-field stiffness scale (uniaxial + cubic)
	PrecondBlock    = 0    // 0: point Jacobi; b>=1: block Jacobi with b x b (x b) tiles
	PrecondShift    = 1e-3 // relative diagonal shift of the block matrices (regularizes isolated blocks)
	PrecondCache    = false // keep the block factorization between Minimize() calls (block Jacobi only)

	precondCache *precond // the cached preconditioner, if any
)

func init() {
	DeclVar("MinimizerPrecondExchange", &PrecondExchange, "Include exchange term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondAnis", &PrecondAnis, "Include anisotropy term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondDemag", &PrecondDemag, "Include demag self-term in the Minimize preconditioner (default true)")
	DeclVar("MinimizerPrecondBlock", &PrecondBlock, "Minimize preconditioner block size: 0 = point Jacobi, b>=1 = block Jacobi with b x b (x b) tiles (default 0)")
	DeclVar("MinimizerPrecondShift", &PrecondShift, "Relative diagonal shift of the block Jacobi matrices (default 1e-3)")
	DeclVar("MinimizerPrecondCache", &PrecondCache, "Reuse the block Jacobi factorization between Minimize() calls while the stiffness field, exchange table and mesh are unchanged (default false)")
	DeclFunc("MinimizerPrecondReset", ResetPrecondCache, "Discard the cached block Jacobi factorization")
	DeclFunc("MinimizerPrecondSelfTest", PrecondSelfTest, "Self-test of the block Jacobi preconditioner: returns the relative error of P(P^-1 s) - s for a random field s (expect ~1e-6..1e-5). Needs MinimizerPrecondBlock >= 1.")
}

// Everything the minimizer needs to apply the preconditioner during one Minimize() call.
type precond struct {
	block int // 0: point Jacobi (p, pinv); >0: block Jacobi

	// point Jacobi
	p, pinv *data.Slice

	// block Jacobi
	d, L, scratch *data.Slice // stiffness field [T]; banded Cholesky factors of all tiles; solve scratch
	ms            cuda.MSlice
	hasMs         bool
	aex           cuda.SymmLUT
	reg           *cuda.Bytes
	mesh          *data.Mesh
	tile, nTiles  [3]int
	perm, bw      int
	scale, shift  float32

	// what the factorization was built from (cache validation)
	size [3]int
	cell [3]float64
	lex  [NREGION * (NREGION + 1) / 2]float32
}

// dst = P src. If project, the result is made perpendicular to m (block Jacobi only;
// point Jacobi with a scalar P is already tangent). dst and src must be different slices.
func (pc *precond) apply(dst, src, m *data.Slice, project bool) {
	if pc.block == 0 {
		cuda.ScaleVec(dst, src, pc.p)
		return
	}
	cuda.PrecondBlockSolve(dst, src, pc.L, pc.scratch, m, pc.ms, pc.mesh, pc.tile, pc.perm, pc.bw, pc.nTiles, pc.scale, project)
}

// dst = P^-1 src. dst and src must be different slices.
func (pc *precond) applyInv(dst, src, m *data.Slice) {
	if pc.block == 0 {
		cuda.ScaleVec(dst, src, pc.pinv)
		return
	}
	cuda.PrecondBlockMatVec(dst, src, pc.d, m, pc.ms, pc.aex, pc.reg, pc.mesh, pc.tile, 1/pc.scale, pc.shift)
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
	if pc.L != nil {
		pc.L.Free()
		pc.L = nil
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
func (pc *precond) matches(d *data.Slice, block int, size [3]int, mesh *data.Mesh) bool {
	if pc.block != block || pc.size != size || pc.shift != float32(PrecondShift) {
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

	// cache hit: keep the factorization, refresh the handles that may have moved
	if PrecondCache && block > 0 && precondCache != nil && precondCache.matches(d, block, size, mesh) {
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

	// block Jacobi
	tile, nTiles, perm, bw := blockLayout(block, size)
	n := tile[0] * tile[1] * tile[2]
	if n > precondMaxTile {
		util.Fatal(fmt.Sprintf("MinimizerPrecondBlock=%d: tile has %d cells, max is %d", block, n, precondMaxTile))
	}
	nT := nTiles[0] * nTiles[1] * nTiles[2]
	nL := nT * n * (bw + 1)
	if float64(nL)*4 > 4e9 {
		util.Fatal(fmt.Sprintf("MinimizerPrecondBlock=%d: factor storage would be %.1f GB", block, float64(nL)*4/1e9))
	}

	pc.block = block
	pc.d = d
	pc.ms, pc.hasMs = Ms, true
	pc.aex = lex2.Gpu()
	pc.reg = regions.Gpu()
	pc.mesh = mesh
	pc.tile, pc.nTiles, pc.perm, pc.bw = tile, nTiles, perm, bw
	pc.scale = dmin
	pc.shift = float32(PrecondShift)
	pc.size = size
	pc.cell = mesh.CellSize()
	pc.lex = lex2.lut
	pc.L = cuda.NewSlice(1, [3]int{nL, 1, 1})
	pc.scratch = cuda.NewSlice(1, [3]int{3 * n * nT, 1, 1})

	// pivot statistics: {tiles with clamped pivot, clamped pivots, smallest relative pivot}
	stats := cuda.NewSlice(1, [3]int{3, 1, 1})
	hs := data.NewSlice(1, [3]int{3, 1, 1})
	hv := hs.Host()[0]
	hv[0], hv[1], hv[2] = 0, 0, 3e38
	data.Copy(stats, hs)

	cuda.PrecondBlockFactor(pc.L, d, m, Ms, pc.aex, pc.reg, mesh, tile, perm, bw, nTiles, pc.shift, stats)

	st := stats.HostCopy().Host()[0]
	stats.Free()
	if st[0] > 0 {
		util.Log(fmt.Sprintf("precond: WARNING: %d of %d tiles are not positive definite (%d pivots clamped); block Jacobi may be ineffective there. Try a smaller MinimizerPrecondBlock or a larger MinimizerPrecondShift",
			int(st[0]), nT, int(st[1])))
	}
	minRel := float64(st[2])

	if PrecondCache {
		precondCache = pc
	}

	if MinimizeVerbose {
		order := "xyz"
		util.Log(fmt.Sprintf("precond: block=%d tile=%v tiles=%v (%d) order=%c%c%c bw=%d factor storage=%.1f MB, smallest relative pivot=%.2e",
			block, tile, nTiles, nT, order[perm&3], order[(perm>>2)&3], order[(perm>>4)&3], bw, float64(nL)*4/1e6, minRel))
	}
	return pc
}

// Self-test: builds the preconditioner for the current state and checks that apply() inverts
// applyInv() on a random field. The two use independent kernels (banded solve vs tile stencil),
// so a bug in the factorization or solve (or a warp synchronization problem) shows up as a
// large or erratic error. Returns max|P(P^-1 s) - s| / max|s|, or -1 if block Jacobi is off.
func PrecondSelfTest() float64 {
	if PrecondBlock <= 0 {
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

	pc.applyInv(tmp, s, m)
	pc.apply(out, tmp, m, false)
	cuda.Madd2(tmp, out, s, 1, -1)
	rel := cuda.MaxVecNorm(tmp) / cuda.MaxVecNorm(s)
	util.Log(fmt.Sprintf("precond self-test: block=%d tile=%v bw=%d relative error %g", pc.block, pc.tile, pc.bw, rel))
	return float64(rel)
}
