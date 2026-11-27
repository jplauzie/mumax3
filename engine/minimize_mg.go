package engine

// Glue between the engine (Msat, Aex, regions, effective field) and the
// multigrid preconditioner in package cuda.
//
// Everything that depends on engine internals is in this one file, so that it is easy
// to adapt. Lines marked ADAPT use engine API from memory and may differ in your tree.

import (
	"math"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

var (
	MinimizeMG       bool    = false // enable multigrid preconditioning in Minimize()
	MGSigmaFloor     float64 = 0.05  // sigma >= MGSigmaFloor * mu0 * Ms
	MGSigmaFromField bool    = true  // sigma = max(m.B_eff, floor); false: floor only (no extra field evaluation)
	MGChebDegree     int     = 2     // Chebyshev smoother degree
	MGChebLow        float64 = 0.25  // lower edge of smoothed interval / lambda_max
	MGCoarseFactor   float64 = 0.5   // coarse face weight scale in coarsened directions
	MGCoarsestSize   int     = 256   // coarsest level size (dense inverse)
	MGRefresh        int     = 0     // rebuild sigma and hierarchy every this many steps (0 = never)
	MGDebugEvery     int     = 0     // also log every N-th step of each Minimize() call (0 = off)
	MGDebugSteps     int     = 0     // log h, dm and torque for the first N steps of each Minimize() call (both methods)
	MGMaxRotation    float64 = 1.0   // cap on |h|*max|p| per step (rad-like), 0 = no cap
	MGAbsStep        bool    = false // replace a negative BB step by its absolute value (always descend)
	MGPositiveStep   bool    = false // replace non-positive BB steps by 2|h| (heuristic, off by default)
	MGRefreshFirst   int     = 10    // one extra rebuild at this step of each Minimize() call (0 or negative = off)
)

func init() {
	DeclFunc("MGCheckExchange", MGCheckExchange, "Diagnostic for the multigrid preconditioner: compares its exchange operator with the engine's exchange field of the current magnetization. Returns max|Ms*B_ex - (-A m)| / max|Ms*B_ex|; values around 1e-6 or smaller mean the operator matches the engine, larger values mean a mismatch (e.g. inter-region exchange scaling).")
	DeclVar("MinimizerMultigrid", &MinimizeMG, "Use a multigrid preconditioner for the steepest-descent minimizer (default false)")
	DeclVar("MGSigmaFloor", &MGSigmaFloor, "Multigrid: lower bound of the diagonal shift, as a fraction of mu0*Ms (default 0.05)")
	DeclVar("MGSigmaFromField", &MGSigmaFromField, "Multigrid: derive the diagonal shift from m.B_eff (one extra field evaluation per setup)")
	DeclVar("MGChebDegree", &MGChebDegree, "Multigrid: Chebyshev smoother degree (default 2)")
	DeclVar("MGChebLow", &MGChebLow, "Multigrid: lower edge of the smoothed spectrum as fraction of lambda_max (default 0.25)")
	DeclVar("MGCoarseFactor", &MGCoarseFactor, "Multigrid: scale of coarse exchange weights in coarsened directions (default 0.5)")
	DeclVar("MGCoarsestSize", &MGCoarsestSize, "Multigrid: stop coarsening below this number of cells (default 256)")
	DeclVar("MGDebugEvery", &MGDebugEvery, "Also log the step size, max dm and max torque at every N-th step of every Minimize() call (default 0 = off)")
	DeclVar("MGDebugSteps", &MGDebugSteps, "Log the step size, max dm and max torque for the first N steps of every Minimize() call (default 0 = off)")
	DeclVar("MGMaxRotation", &MGMaxRotation, "Multigrid: cap on h*max|p| per minimizer step, 0 disables (default 1)")
	DeclVar("MGAbsStep", &MGAbsStep, "Multigrid: replace a negative BB step by its absolute value, so every step descends (default false)")
	DeclVar("MGPositiveStep", &MGPositiveStep, "Multigrid: replace non-positive BB steps by 2|h| (default false: negative steps are allowed)")
	DeclVar("MGPoolWorkspace", &cuda.MGPoolLevel0, "Multigrid: take the fine-level workspace from the buffer pool (needs a higher buffer limit in buffer.go; default false)")
	DeclVar("MGRefresh", &MGRefresh, "Multigrid: rebuild the preconditioner every N minimizer steps, 0 = never (default 0)")
	DeclVar("MGRefreshFirst", &MGRefreshFirst, "Multigrid: rebuild the preconditioner once at this step of each Minimize() call, <=0 = off (default 10)")
}

// Look-up table of 2*A_ij (J/m) for all region pairs, in the layout used by the multigrid kernels
// (index r1*NREGION + r2). It is taken directly from the engine's own exchange table lex2 (see exchange.go),
// which already holds scale*harmonicMean(Aex_i, Aex_j) + inter for each region pair, so ext_ScaleExchange,
// ext_InterExchange and zero-Msat regions are handled exactly as in the exchange kernel. The kernel multiplies
// this table by 2/d^2, hence the factor 2 here (weights are 2*A_ij/d^2).
func mgExchangeLUT() []float32 {
	lex2.update() // refresh the cached table if Aex, Msat or the scaling changed
	lut := make([]float32, NREGION*NREGION)
	for r1 := 0; r1 < NREGION; r1++ {
		for r2 := 0; r2 < NREGION; r2++ {
			lut[r1*NREGION+r2] = 2 * lex2.lut[symmidx(r1, r2)]
		}
	}
	return lut
}

// mgMsSlice returns the per-cell Ms (A/m) including the geometry volume fraction (Ms = 0 in empty cells),
// and a function that releases any temporary buffers. ADAPT: Msat.Slice(), geometry.Gpu(), IsNil(), cuda.Mul.
func mgMsSlice(m *data.Slice) (*data.Slice, func()) {
	orig, recycle := Msat.Slice()
	ms := orig
	var frees []func()
	if recycle {
		frees = append(frees, func() { cuda.Recycle(orig) })
	}
	// Geometry is stored separately from Msat (volume fraction per cell, 0 outside the shape).
	if vol := geometry.Gpu(); !vol.IsNil() {
		msg := cuda.Buffer(1, m.Size())
		cuda.Mul(msg, orig, vol)
		frees = append(frees, func() { cuda.Recycle(msg) })
		ms = msg
	}
	return ms, func() {
		for _, f := range frees {
			f()
		}
	}
}

// MGCheckExchange compares the multigrid operator (with a negligible diagonal shift) against the engine's own
// exchange field for the current magnetization: the operator satisfies -A m = Ms * B_ex when its weights equal
// the exchange coupling of exchange.cu (regions, geometry, periodic boundaries, cell sizes).
// It returns max|Ms*B_ex - (-A m)| / max|Ms*B_ex| over all cells and components.
func MGCheckExchange() float64 {
	m := M.Buffer()
	size := m.Size()
	mesh := M.Mesh()

	cfg := cuda.DefaultMGConfig()
	cfg.SigmaFloor = 1e-12 // makes the diagonal shift negligible
	mg := cuda.NewMG(mesh.Size(), mesh.CellSize(), mesh.PBC(), cfg)
	defer mg.Free()

	ms, release := mgMsSlice(m)
	defer release()
	if err := mg.Setup(m, nil, ms, regions.Gpu(), mgExchangeLUT()); err != nil {
		util.Log("MGCheckExchange: setup failed:", err)
		return -1
	}

	zero := cuda.Buffer(3, size)
	defer cuda.Recycle(zero)
	cuda.Zero(zero)
	r := cuda.Buffer(3, size)
	defer cuda.Recycle(r)
	mg.Residual(r, zero, m) // r = -A m

	bex := cuda.Buffer(3, size)
	defer cuda.Recycle(bex)
	cuda.Zero(bex)
	AddExchangeField(bex) // engine exchange field in Tesla. ADAPT: signature

	toHost := func(s *data.Slice) *data.Slice {
		h := data.NewSlice(s.NComp(), size)
		data.Copy(h, s)
		return h
	}
	rh, bh, mh := toHost(r).Host(), toHost(bex).Host(), toHost(ms).Host()[0]

	var maxDiff, maxRef float64
	for c := 0; c < 3; c++ {
		for i := range mh {
			ref := float64(mh[i]) * float64(bh[c][i])
			d := math.Abs(float64(rh[c][i]) - ref)
			if d > maxDiff {
				maxDiff = d
			}
			if a := math.Abs(ref); a > maxRef {
				maxRef = a
			}
		}
	}
	if maxRef == 0 {
		util.Log("MGCheckExchange: the exchange field is zero everywhere; use a non-uniform magnetization")
		return -1
	}
	util.Log("MGCheckExchange: max|Ms*B_ex| =", maxRef, " max|difference| =", maxDiff, " relative =", maxDiff/maxRef)
	return maxDiff / maxRef
}

// setupMultigrid (re)computes sigma and rebuilds the operator hierarchy for the current state.
func setupMultigrid(mg *cuda.MG) error {
	m := M.Buffer()

	ms, release := mgMsSlice(m)
	defer release()

	var beff *data.Slice
	if MGSigmaFromField {
		beff = cuda.Buffer(3, m.Size())
		defer cuda.Recycle(beff)
		SetEffectiveField(beff) // ADAPT: total effective field in Tesla
	}
	return mg.Setup(m, beff, ms, regions.Gpu(), mgExchangeLUT())
}

// newMultigrid creates the preconditioner, or returns nil (with a log message) if it cannot be built.
func newMultigrid() *cuda.MG {
	mesh := M.Mesh()
	cfg := cuda.MGConfig{
		ChebDegree:   MGChebDegree,
		ChebLowFrac:  MGChebLow,
		CoarsestMax:  MGCoarsestSize,
		CoarseFactor: MGCoarseFactor,
		SigmaFloor:   MGSigmaFloor,
	}
	mg := cuda.NewMG(mesh.Size(), mesh.CellSize(), mesh.PBC(), cfg)
	if err := setupMultigrid(mg); err != nil {
		util.Log("minimize: multigrid preconditioner disabled:", err)
		mg.Free()
		return nil
	}
	util.Log("minimize:", mg.Info())
	return mg
}
