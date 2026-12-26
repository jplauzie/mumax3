package engine

import (
	"fmt"
	"math"
	"time"
	"unsafe"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/cuda/cu"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// Based heavily on "Numerical Optimization" by Nocedal and Wright, 2nd edition, Springer, 2006.

var (
	LBFGSTolerance float64 = 1e-5
	LBFGSMaxIter   int     = 10000
	//Nocedal suggests between 3-20, currently mumax is limited to ~10-11 otherwise buffer.go will think there is a memory leak and panic
	LBFGSHistory       int     = 5
	LBFGSMaxStepAngle  float64 = 89.0 // max degrees any cell's m may rotate in one trial step (<=0 disables), clamped to a max of 89
	LBFGSPersist       bool    = false
	LBFGSMinimizerStop float64 = 1e-6
	LBFGSMaxTorqueStop float64 = 0 // if >0, converge when max torque drops below this (absolute, same units as GetMaxTorque).
	// energy tolerance of the Hager-Zhang approximate-Wolfe acceptance, in units of the float32 energy noise
	// estimate (fnoise = 4*f32eps*max(|E|, sum|E_i|)). 0 disables it.
	LBFGSApproxWolfeNoise float64 = 1
	// global ceiling for that acceptance, in units of LBFGSApproxWolfeNoise*fnoise above the lowest energy accepted
	// in the current run: f <= fBest + LBFGSApproxCeiling*LBFGSApproxWolfeNoise*fnoise. 0 disables it.
	LBFGSApproxCeiling float64 = 2
	// which convergence test ends the run (the stuck exit and LBFGSMaxTorqueStop apply in every mode):
	//   0: the L-BFGS tests (default): gradient test and the combined energy/dM/gradient test
	//   1: the steepest-descent test: max dM over the last MinimizerSamples steps <= LBFGSMinimizerStop
	LBFGSStopMode int = 0
)
var persistentLBFGS *LBFGSMinimizer

func init() {
	DeclFunc("MinimizeLBFGS", RunMinimizeLBFGS, "Use the L-BFGS method to minimize the total energy. Returns true if convergence is reached, or false if the wall-clock time limit is exceeded.")
	DeclVar("LBFGSTolerance", &LBFGSTolerance, "Convergence tolerance for the L-BFGS minimizer (default: 1e-5).")
	DeclVar("LBFGSMaxIter", &LBFGSMaxIter, "Maximum number of iterations for the L-BFGS minimizer (default: 10000).")
	DeclVar("LBFGSHistory", &LBFGSHistory, "Number of previous gradients to store for the L-BFGS inverse Hessian approximation (default: 5).")
	DeclVar("LBFGSMaxStepAngle", &LBFGSMaxStepAngle, "Maximum angle (degrees) magnetization may rotate in a single L-BFGS trial step; prevents jumping to an unrelated energy basin. Set <=0 to disable (default: 89).")
	DeclVar("LBFGSPersist", &LBFGSPersist, "If true, reuse the L-BFGS curvature history across MinimizeLBFGS() calls instead of resetting each time. Useful for parameter sweeps with small steps between calls (default: false).")
	DeclVar("LBFGSMinimizerStop", &LBFGSMinimizerStop, "Minimum change in M for convergence (default: 1e-6). Only used with LBFGSStopMode = 1.")
	DeclVar("LBFGSMaxTorqueStop", &LBFGSMaxTorqueStop, "If >0, L-BFGS stops once the maximum torque drops below this value (absolute), independent of LBFGSTolerance. 0 disables this check (default: 0).")
	DeclVar("LBFGSApproxWolfeNoise", &LBFGSApproxWolfeNoise, "Hager-Zhang approximate-Wolfe acceptance in the L-BFGS line search: a step with f <= f0 + this*noise and a flattened slope is accepted even if Armijo fails by less than that. Noise is the float32 energy resolution estimate. 0 disables (default: 1).")
	DeclVar("LBFGSApproxCeiling", &LBFGSApproxCeiling, "Global limit on the L-BFGS approximate-Wolfe acceptance: the energy must also stay below (lowest accepted energy of the run) + this*LBFGSApproxWolfeNoise*noise, so the per-step allowance cannot accumulate into an upward drift. 0 disables (default: 2).")
	DeclVar("LBFGSStopMode", &LBFGSStopMode, "Which convergence test L-BFGS uses. 0: the L-BFGS tests (default), controlled by LBFGSTolerance. 1: the steepest-descent test of Minimize(): stop once the max change of M over the last MinimizerSamples steps is <= LBFGSMinimizerStop. LBFGSMaxTorqueStop (if >0) and the no-descent-step exit apply in both modes.")
}

func RunMinimizeLBFGS() bool {
	if LBFGSHistory < 1 {
		util.Fatalf("LBFGSHistory must be >= 1, got %d", LBFGSHistory)
	}
	if LBFGSStopMode < 0 || LBFGSStopMode > 1 {
		util.Fatalf("LBFGSStopMode must be 0 or 1, got %d", LBFGSStopMode)
	}
	var minimizer *LBFGSMinimizer
	if LBFGSPersist {
		if persistentLBFGS == nil {
			persistentLBFGS = NewLBFGSMinimizer(LBFGSTolerance, LBFGSMaxIter)
			persistentLBFGS.History = LBFGSHistory
		}
		minimizer = persistentLBFGS
		// cheap scalar settings can always be refreshed
		minimizer.Tolerance = LBFGSTolerance
		minimizer.MaxIter = LBFGSMaxIter
		minimizer.MaxStepAngle = LBFGSMaxStepAngle

		// History/grid size changes invalidate the allocated buffers - free and let it lazily reinit (wipes history)
		if minimizer.initialized && (minimizer.History != LBFGSHistory || minimizer.grad.Size() != M.Buffer().Size()) {
			minimizer.freeBuffers() // explicit reinit: always actually free, even if persisted
		}
		minimizer.History = LBFGSHistory
	} else {
		// Persistence turned off: release the persisted instance (its GPU buffers otherwise stay allocated)
		// and forget its curvature history.
		if persistentLBFGS != nil {
			persistentLBFGS.freeBuffers()
			persistentLBFGS = nil
		}
		minimizer = NewLBFGSMinimizer(LBFGSTolerance, LBFGSMaxIter)
		minimizer.History = LBFGSHistory
		minimizer.MaxStepAngle = LBFGSMaxStepAngle
	}
	return minimizer.MinimizeLBFGS()
}

// All inner products in the two-loop recursion, the curvature test and H0k use the
// Ms-weighted metric <a,b> = Σ_i Ms_i a_i·b_i (cuda.WeightedDot*), without the cell volume V.
// V is a constant factor that cancels in every ratio the algorithm forms (rho, alpha, beta, H0k),
// so it is only applied on the host, in float64, where the line search needs true slopes.
type LBFGSMinimizer struct {
	Tolerance    float64
	MaxIter      int
	History      int // 'm' parameter in L-BFGS (default: 5)
	MaxStepAngle float64

	// --- internal state, lazily allocated on the first Step() call ---
	initialized bool

	grad, grad_old, x_old, q, s, y, searchDir *data.Slice
	s_point_vec, y_point_vec                  []*data.Slice
	rho                                       []float64 // cached 1/(y·s), computed once when each pair is inserted, indexed in parallel with s_point_vec/y_point_vec

	f, f_old, H0k, gradNorm       float64
	fBest                         float64 // lowest accepted energy of the current run, reference for the approximate-Wolfe ceiling
	fScale                        float64 // energy noise scale (max(|E|, Σ|E_i|)) at the current M, see lastEnergyScale
	eps, eps2, epsr, tolf2, tolf3 float64

	iter, globIter           int
	converged                bool
	stuck                    bool
	lastDm                   fifoRing         // reported to GUI as LastErr, same as SD
	dAlpha                   []unsafe.Pointer // mHist device scalars, alpha[i] kept resident across backward+forward
	dNumerator, dBeta, dDiff unsafe.Pointer
}

// NewLBFGSMinimizer initializes a new L-BFGS minimizer configuration.
func NewLBFGSMinimizer(tolerance float64, maxIter int) *LBFGSMinimizer {
	return &LBFGSMinimizer{
		Tolerance:    tolerance,
		MaxIter:      maxIter,
		History:      5,
		MaxStepAngle: LBFGSMaxStepAngle,
	}
}

func (l *LBFGSMinimizer) EnergyAndGradient(g *data.Slice) float64 {
	M.normalize()
	torqueFn(g)
	cuda.Madd2(g, g, g, -1.0, 0.0)
	return minimizerEnergy()
}

// init lazily allocates persistent GPU buffers and history slots. Only
// runs once per minimizer instance (or after Free() due to a History/grid
// size change).
func (l *LBFGSMinimizer) init() {
	m := M.Buffer()
	size := m.Size()

	l.grad = cuda.Buffer(3, size)
	l.grad_old = cuda.Buffer(3, size)
	l.x_old = cuda.Buffer(3, size)
	l.q = cuda.Buffer(3, size)
	l.s = cuda.Buffer(3, size)
	l.y = cuda.Buffer(3, size)
	l.searchDir = cuda.Buffer(3, size)

	l.dAlpha = make([]unsafe.Pointer, l.History)
	for i := range l.dAlpha {
		l.dAlpha[i] = cuda.MemAlloc(cu.SIZEOF_FLOAT32)
	}
	l.dNumerator = cuda.MemAlloc(cu.SIZEOF_FLOAT32)
	l.dBeta = cuda.MemAlloc(cu.SIZEOF_FLOAT32)
	l.dDiff = cuda.MemAlloc(cu.SIZEOF_FLOAT32)

	mHist := l.History
	l.s_point_vec = make([]*data.Slice, mHist)
	l.y_point_vec = make([]*data.Slice, mHist)
	for i := 0; i < mHist; i++ {
		l.s_point_vec[i] = cuda.Buffer(3, size)
		l.y_point_vec[i] = cuda.Buffer(3, size)
	}

	l.rho = make([]float64, mHist)
	l.eps = f32eps
	l.eps2 = math.Sqrt(l.eps)
	l.epsr = math.Pow(l.eps, 0.9)
	l.H0k = 1.0
	l.iter = 0
	l.resetRunState()

	l.initialized = true
}

// resetRunState re-evaluates the objective/gradient at the current state
// and clears per-call bookkeeping (globIter, converged, GUI ring buffer).
// It deliberately leaves the L-BFGS curvature history (s_point_vec,
// y_point_vec, H0k, iter) untouched, so a persisted minimizer keeps its
// warm-started curvature estimate across calls.
func (l *LBFGSMinimizer) resetRunState() {
	l.tolf2 = math.Sqrt(l.Tolerance)
	l.tolf3 = math.Pow(l.Tolerance, 1.0/3.0)

	l.f = l.EnergyAndGradient(l.grad)
	if math.IsNaN(l.f) || math.IsInf(l.f, 0) {
		// a non-finite energy at the accepted magnetization cannot be rolled back
		panic("Minimize: non-finite energy at the accepted magnetization")
	}
	l.fScale = lastEnergyScale
	l.fBest = l.f
	l.gradNorm = float64(cuda.MaxVecNorm(l.grad))
	setMaxTorque(l.grad)

	l.globIter = 0
	l.converged = false
	l.stuck = false
	l.lastDm = FifoRing(DmSamples)

}

// fallbackStep is the last resort after a failed line search with no curvature history:
// it tries the fixed displacements from sdFallbackDisplacements along searchDir.
func (l *LBFGSMinimizer) fallbackStep(baseScale float64) bool {
	maxDirNorm := float64(cuda.MaxVecNorm(l.searchDir))
	if maxDirNorm > 0 { // zero (or NaN) direction: nothing to step along
		for _, d := range sdFallbackDisplacements {
			lsMoveTo(l.x_old, l.searchDir, d/maxDirNorm)
			f := l.EnergyAndGradient(l.grad)
			if f <= l.f_old+4*f32eps*lastEnergyScale { // false for NaN
				l.f = f
				l.fScale = lastEnergyScale
				return true
			}
		}
	}

	// if no fallback step was accepted, restore the base point
	data.Copy(M.Buffer(), l.x_old)
	data.Copy(l.grad, l.grad_old)
	l.f = l.f_old
	l.fScale = baseScale
	return false
}

// Step executes a single outer L-BFGS iteration: two-loop recursion, line search, and history update.
func (l *LBFGSMinimizer) Step() {
	if !l.initialized {
		l.init()
	} else if l == persistentLBFGS && l.globIter == 0 {
		// Re-sync f/grad since the last call, curvature history (s_point_vec/y_point_vec/H0k/iter) persists
		l.resetRunState()
	}

	ms := Msat.MSlice()
	defer ms.Recycle()
	V := cellVolume() // applied on the host in float64; keeps ~1e-26 out of float32

	mHist := l.History
	l.f_old = l.f
	data.Copy(l.x_old, M.Buffer())
	data.Copy(l.grad_old, l.grad)
	data.Copy(l.q, l.grad)

	k := l.iter
	if mHist < k {
		k = mHist
	}

	// NW&W Algo 7.4: Backward pass -- fully device-resident, zero host syncs.
	for i := k - 1; i >= 0; i-- {
		cuda.WeightedDotInto(l.s_point_vec[i], l.q, ms, l.dNumerator) // numerator = <s_i, q>
		cuda.ScaleInto(l.dAlpha[i], l.dNumerator, float32(l.rho[i]))  // alpha[i] = rho[i]*numerator, kept for forward pass
		cuda.ScaleInto(l.dDiff, l.dNumerator, float32(-l.rho[i]))     // dDiff = -alpha[i], scratch
		cuda.Madd2Ptr(l.q, l.q, l.y_point_vec[i], 1.0, l.dDiff)       // q -= alpha[i]*y_i
	}

	// Scale q by H0k -- host-known scalar carried over from the previous
	// iteration's history update, no sync needed here.
	cuda.Madd2(l.q, l.q, l.q, float32(l.H0k), 0.0)

	// Forward pass -- fully device-resident.
	for i := 0; i < k; i++ {
		cuda.WeightedDotInto(l.y_point_vec[i], l.q, ms, l.dNumerator)  // numerator = <y_i, q>
		cuda.ScaleInto(l.dBeta, l.dNumerator, float32(l.rho[i]))       // beta = rho[i]*numerator
		cuda.ScalarMadd2Into(l.dDiff, l.dAlpha[i], l.dBeta, 1.0, -1.0) // dDiff = alpha[i] - beta
		cuda.Madd2Ptr(l.q, l.q, l.s_point_vec[i], 1.0, l.dDiff)        // q += (alpha[i]-beta)*s_i
	}

	// The two-loop result mixes vectors from different points, so q is generally not tangent
	// to the sphere at x_old. Project it, q -= (q.m) m.
	cuda.TangentProject(l.q, l.x_old)

	cuda.Madd2(l.searchDir, l.q, l.q, -1.0, 0.0) // searchDir = -q

	// slope0 = φ'(0) = V Σ Ms g·searchDir: the same quantity the line search uses, so the
	// descent test below and the search can't disagree.
	slope0 := lsSlopeAt(l.grad, l.x_old, l.searchDir, ms, V, 0)
	maxDirNorm := cuda.MaxVecNorm(l.q)

	// The initial trial step. 1/|g|_inf (max displacement ~1) is only a sensible guess when the direction
	// carries no length scale, i.e. it is the raw gradient: no curvature pairs (iter == 0) and H0k still at its
	// initial value 1.
	isFirstIter := (l.iter == 0 && l.H0k == 1.0)
	if !(slope0 < 0) { // also catches NaN
		// not a descent direction: drop the curvature information and fall back to steepest descent
		data.Copy(l.q, l.grad)
		l.iter = 0
		isFirstIter = true                           // no curvature info survives this reset either
		cuda.Madd2(l.searchDir, l.q, l.q, -1.0, 0.0) // searchDir = -q
		slope0 = lsSlopeAt(l.grad, l.x_old, l.searchDir, ms, V, 0)
		maxDirNorm = l.gradNorm // q == grad after the reset, norm already known
	}

	baseScale := l.fScale // energy noise scale at the base point
	var ok bool
	l.f, _, ok = l.LBFGS_linesearch(l.x_old, l.f, baseScale, slope0, l.grad, l.searchDir, maxDirNorm, isFirstIter, ms, V)
	if ok {
		l.fScale = lastEnergyScale // the last evaluation was at the accepted point
	} else {
		// The search failed: M and grad are back at the base point and l.f is unchanged (see LBFGS_linesearch).
		if l.iter > 0 {
			// The quasi-Newton direction failed: the history may describe the wrong landscape.
			// Drop it and retry from the same point as steepest descent on the next Step().
			l.iter = 0
			l.H0k = 1.0
			return
		}
		// No curvature history to blame: fixed displacements along the steepest-descent direction.
		if !l.fallbackStep(baseScale) {
			// No descent step exists at float32 resolution: M == x_old, grad is the gradient there.
			fmt.Printf("WARNING: LBFGS_Minimizer: no descent step found, max|grad|=%e; declaring converged\n", l.gradNorm)
			l.stuck = true
			setMaxTorque(l.grad) // still report the torque to the user
			NSteps++
			return
		}
	}

	if l.f < l.fBest {
		l.fBest = l.f
	}
	f1 := 1.0 + math.Abs(l.f)
	l.gradNorm = float64(cuda.MaxVecNorm(l.grad))
	setMaxTorque(l.grad) // report to GUI, should be made lazy like # 412

	if LBFGSStopMode == 0 && l.gradNorm < (l.epsr*f1) {
		l.converged = true
		return
	}

	// Explicit user-set absolute torque stop, directly comparable across
	// minimizers if they check the same quantity (max torque, absolute units).
	if LBFGSMaxTorqueStop > 0 && l.gradNorm <= LBFGSMaxTorqueStop {
		l.converged = true
		return
	}

	// s = M.Buffer() - x_old
	cuda.Madd2(l.s, M.Buffer(), l.x_old, 1.0, -1.0)

	maxAbsSf32 := cuda.MaxVecNorm(l.s)
	maxAbsS := float64(maxAbsSf32)
	l.lastDm.Add(maxAbsSf32)
	setLastErr(l.lastDm.Max()) // report to GUI, same convention as Minimizer. should also be lazy like # 412?

	if LBFGSStopMode == 1 {
		// dM-based stop, same rule as SD
		if l.lastDm.count >= len(l.lastDm.data) && l.lastDm.Max() <= LBFGSMinimizerStop {
			l.converged = true
		}
	} else {
		maxAbsM := float64(cuda.MaxVecNorm(M.Buffer()))
		// check convergence criteria: relative change in energy, relative change in magnetization, and gradient norm
		if ((l.f_old - l.f) < (l.Tolerance * f1)) && (maxAbsS < (l.tolf2 * (1.0 + maxAbsM))) && (l.gradNorm <= (l.tolf3 * f1)) {
			l.converged = true
		}
	}

	// y = grad - grad_old
	cuda.Madd2(l.y, l.grad, l.grad_old, 1.0, -1.0)
	ys := cuda.WeightedDot(l.y, l.s, ms) // weighted metric (no V: cancels in rho and H0k)
	yy := cuda.WeightedDot(l.y, l.y, ms)
	ss := cuda.WeightedDot(l.s, l.s, ms)

	normY := math.Sqrt(yy)
	normS := math.Sqrt(ss)

	//check Wolfe condition: s^T y > 0, Dennis&Schnabel 9.4.1
	// linesearch guarantees this, except in a failed search, HZ, or angle-cap
	// if it fails, drop the curvature pair and continue at new step/grad
	if ys > l.eps2*normY*normS {
		if l.iter < mHist {
			// copy s,y into the ring buffer
			data.Copy(l.s_point_vec[l.iter], l.s)
			data.Copy(l.y_point_vec[l.iter], l.y)
			l.rho[l.iter] = 1.0 / ys
		} else {
			// if ring buffer is full, rotate oldest out, insert newest
			sTmp := l.s_point_vec[0]
			yTmp := l.y_point_vec[0]
			for i := 0; i < mHist-1; i++ {
				l.s_point_vec[i] = l.s_point_vec[i+1]
				l.y_point_vec[i] = l.y_point_vec[i+1]
				l.rho[i] = l.rho[i+1]
			}
			l.s_point_vec[mHist-1] = sTmp
			l.y_point_vec[mHist-1] = yTmp
			data.Copy(l.s_point_vec[mHist-1], l.s)
			data.Copy(l.y_point_vec[mHist-1], l.y)
			l.rho[mHist-1] = 1.0 / ys
		}
		// update H0k = (s^T y)/(y^T y) for the next iteration
		l.H0k = ys / yy
		l.iter++
	}

	l.globIter++
	NSteps++
}

// freeBuffers releases persistent GPU buffers unconditionally. This is the
// real deallocation logic -- used for genuine cleanup (non-persisted
// instances) and for explicit reinit when History or grid size changes.
func (l *LBFGSMinimizer) freeBuffers() {
	if !l.initialized {
		return
	}
	l.grad.Free()
	l.grad_old.Free()
	l.x_old.Free()
	l.q.Free()
	l.s.Free()
	l.y.Free()
	l.searchDir.Free()
	for i := range l.s_point_vec {
		l.s_point_vec[i].Free()
		l.y_point_vec[i].Free()
	}
	for i := range l.dAlpha {
		cu.DevicePtr(uintptr(l.dAlpha[i])).Free()
	}
	cu.DevicePtr(uintptr(l.dNumerator)).Free()
	cu.DevicePtr(uintptr(l.dBeta)).Free()
	cu.DevicePtr(uintptr(l.dDiff)).Free()
	l.initialized = false
	l.converged = false
	l.stuck = false
	l.globIter = 0
}

// Free satisfies the Stepper interface. RunWhile() calls this
// unconditionally at the start of every run, so the persisted instance
// must survive it -- only freeBuffers() (called explicitly, e.g. on a
// History/grid-size change) actually releases its GPU memory.
func (l *LBFGSMinimizer) Free() {
	if l == persistentLBFGS {
		l.converged = false
		l.stuck = false
		l.globIter = 0
		return
	}
	l.freeBuffers()
}

func (l *LBFGSMinimizer) MinimizeLBFGS() bool {
	MinimizeConverged = false
	TimerStart := time.Now()

	if MinimizeWallClockTime == 0 {
		return MinimizeConverged
	}

	SanityCheck()

	prevType := solvertype
	prevFixDt := FixDt
	prevPrecess := Precess
	t0 := Time
	relaxing = true

	defer func() {
		SetSolver(prevType)
		FixDt = prevFixDt
		Precess = prevPrecess
		Time = t0
		relaxing = false
	}()

	Precess = false
	if stepper != nil && stepper != l {
		stepper.Free()
	}
	stepper = l

	cond := func() bool {
		return WallclockTimer(TimerStart, MinimizeWallClockTime) && l.globIter < l.MaxIter &&
			!l.converged && !l.stuck
	}

	RunWhile(cond)
	pause = true

	// like Minimize(): a run that stopped because no descent step exists counts as converged
	MinimizeConverged = l.converged || l.stuck

	if l != persistentLBFGS {
		stepper.Free()
	}

	return MinimizeConverged
}

// Moré-Thuente search along searchDir from x_old (m0). slope0 is φ'(0) (from
// lsSlopeAt, in the same weighted metric), fScale the energy noise scale at x_old. Moves M along the active curve (straight or Cayley,
// see lsCayley), evaluates the energy (returned) and writes the gradient into g, and returns the true slope.
//
// Contract (same as SD_linesearch):
func (l *LBFGSMinimizer) LBFGS_linesearch(x_old *data.Slice, fval, fScale, slope0 float64, g *data.Slice, searchDir *data.Slice, dirNorm float64, isFirstIter bool, ms cuda.MSlice, V float64) (newF, rate float64, ok bool) {
	rate = 1.0
	if isFirstIter {
		gInfNorm := l.gradNorm
		if gInfNorm > 1e-30 {
			rate = 1 / gInfNorm
		}
	}
	eval := func(step float64) (float64, float64) {
		lsMoveTo(x_old, searchDir, step)
		f := l.EnergyAndGradient(g) // normalizes M, fills g, returns E (and sets lastEnergyScale)
		return f, lsSlopeAt(g, x_old, searchDir, ms, V, step)
	}
	var info int
	newF, rate, info = MTlinesearch(fval, slope0, dirNorm, rate, eval, l.MaxStepAngle, fScale, LBFGSApproxWolfeNoise, l.fBest, LBFGSApproxCeiling)

	ok = rate > 0 && !math.IsNaN(newF) && !math.IsInf(newF, 0) &&
		(info == lsConverged || info == lsAtMaxStep || newF < fval)
	if !ok {
		// M and g may be at a trial point (rate > 0 with lsAtMinStep / lsNoProgress / lsMaxEvals and
		// newF >= fval, or a non-finite trial). Put them back.
		data.Copy(M.Buffer(), x_old)
		data.Copy(g, l.grad_old)
		return fval, 0, false
	}
	return newF, rate, true
}
