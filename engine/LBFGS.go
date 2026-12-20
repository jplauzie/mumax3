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
	LBFGSVerbose   int     = 0
	//Nocedal suggests between 3-20, currently mumax is limited to ~10-11 otherwise buffer.go will think there is a memory leak and panic
	LBFGSHistory       int     = 5
	LBFGSMaxStepAngle  float64 = 89.0 // max degrees any cell's m may rotate in one trial step (<=0 disables), clamped to a max of 89
	LBFGSPersist       bool    = false
	LBFGSMinimizerStop float64 = 1e-6
	LBFGSMaxTorqueStop float64 = 0 // if >0, converge when max torque drops below this (absolute, same units as GetMaxTorque); 0 disables
	// energy tolerance of the Hager-Zhang approximate-Wolfe acceptance, in units of the float32 energy noise
	// estimate (fnoise = f32eps*max(|E|, sum|E_i|)). 0 disables it. Only L-BFGS uses it.
	LBFGSApproxWolfeNoise float64 = 4
	// global ceiling for that acceptance, in units of LBFGSApproxWolfeNoise*fnoise above the lowest energy accepted
	// in the current run: f <= fBest + LBFGSApproxCeiling*LBFGSApproxWolfeNoise*fnoise. 0 disables the ceiling.
	LBFGSApproxCeiling float64 = 2
	// which convergence test ends the run (the stuck exit and LBFGSMaxTorqueStop apply in every mode):
	//   0: the L-BFGS tests (default): gradient test and the combined energy/dM/gradient test
	//   1: the steepest-descent test: max dM over the last MinimizerSamples steps <= LBFGSMinimizerStop
	LBFGSStopMode int = 0
)
var persistentLBFGS *LBFGSMinimizer

// Create a zero-argument wrapper function for the script to call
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
			persistentLBFGS = NewLBFGSMinimizer(LBFGSTolerance, LBFGSMaxIter, LBFGSVerbose)
			persistentLBFGS.History = LBFGSHistory
		}
		minimizer = persistentLBFGS
		// cheap scalar settings can always be refreshed
		minimizer.Tolerance = LBFGSTolerance
		minimizer.MaxIter = LBFGSMaxIter
		minimizer.Verbose = LBFGSVerbose
		minimizer.MaxStepAngle = LBFGSMaxStepAngle

		//gradSizeStr := "nil"
		if minimizer.grad != nil {
			//gradSizeStr = fmt.Sprintf("%v", minimizer.grad.Size())
		}
		//fmt.Printf("PRE-FREE CHECK: initialized=%v minimizer.History=%d LBFGSHistory=%d gradSize=%v mSize=%v\n",
		//	minimizer.initialized, minimizer.History, LBFGSHistory, gradSizeStr, M.Buffer().Size())

		// History/grid size changes invalidate the allocated buffers --
		// free and let it lazily reinit (this does wipe history, unavoidably)
		if minimizer.initialized && (minimizer.History != LBFGSHistory || minimizer.grad.Size() != M.Buffer().Size()) {
			//fmt.Println("PRE-FREE CHECK: freeing due to mismatch")
			minimizer.freeBuffers() // explicit reinit: always actually free, even if persisted

		}
		minimizer.History = LBFGSHistory
	} else {
		// Persistence was turned off: release the persisted instance (its ~2*History+7 GPU buffers would
		// otherwise stay allocated for the rest of the session) and forget its curvature history.
		// freeBuffers is a no-op if it was never initialized; at this point stepper is a normal solver
		// (MinimizeLBFGS's deferred SetSolver replaced it), and even if it were still the old instance,
		// the later stepper.Free() would only hit the initialized guard.
		if persistentLBFGS != nil {
			persistentLBFGS.freeBuffers()
			persistentLBFGS = nil
		}
		minimizer = NewLBFGSMinimizer(LBFGSTolerance, LBFGSMaxIter, LBFGSVerbose)
		minimizer.History = LBFGSHistory
		minimizer.MaxStepAngle = LBFGSMaxStepAngle
	}
	return minimizer.MinimizeLBFGS()
}

// Register the function and variables with the MuMax3 script parser
func init() {
	DeclFunc("MinimizeLBFGS", RunMinimizeLBFGS, "Use the L-BFGS method to minimize the total energy. Returns true if convergence is reached, or false if the wall-clock time limit is exceeded.")

	DeclVar("LBFGSTolerance", &LBFGSTolerance, "Convergence tolerance for the L-BFGS minimizer (default: 1e-5).")
	DeclVar("LBFGSMaxIter", &LBFGSMaxIter, "Maximum number of iterations for the L-BFGS minimizer (default: 10000).")
	DeclVar("LBFGSVerbose", &LBFGSVerbose, "Verbosity level of the L-BFGS minimizer: 0=silent, 1=basic, 2=detailed (default: 0).")
	DeclVar("LBFGSHistory", &LBFGSHistory, "Number of previous gradients to store for the L-BFGS inverse Hessian approximation (default: 5).")
	DeclVar("LBFGSMaxStepAngle", &LBFGSMaxStepAngle, "Maximum angle (degrees) magnetization may rotate in a single L-BFGS trial step; prevents jumping to an unrelated energy basin. Set <=0 to disable (default: 89).")
	DeclVar("LBFGSPersist", &LBFGSPersist, "If true, reuse the L-BFGS curvature history across MinimizeLBFGS() calls instead of resetting each time. Useful for parameter sweeps with small steps between calls (default: false).")
	DeclVar("LBFGSMinimizerStop", &LBFGSMinimizerStop, "Minimum change in M for convergence (default: 1e-6). Only used with LBFGSStopMode = 1.")
	DeclVar("LBFGSMaxTorqueStop", &LBFGSMaxTorqueStop, "If >0, L-BFGS stops once the maximum torque drops below this value (absolute), independent of LBFGSTolerance. 0 disables this check (default: 0).")
	DeclVar("LBFGSApproxWolfeNoise", &LBFGSApproxWolfeNoise, "Hager-Zhang approximate-Wolfe acceptance in the L-BFGS line search: a step with f <= f0 + this*noise and a flattened slope is accepted even if Armijo fails by less than that. Noise is the float32 energy resolution estimate. 0 disables (default: 4).")
	DeclVar("LBFGSApproxCeiling", &LBFGSApproxCeiling, "Global limit on the L-BFGS approximate-Wolfe acceptance: the energy must also stay below (lowest accepted energy of the run) + this*LBFGSApproxWolfeNoise*noise, so the per-step allowance cannot accumulate into an upward drift. 0 disables (default: 2).")
	DeclVar("LBFGSStopMode", &LBFGSStopMode, "Which convergence test L-BFGS uses. 0: the L-BFGS tests (default), controlled by LBFGSTolerance. 1: the steepest-descent test of Minimize(): stop once the max change of M over the last MinimizerSamples steps is <= LBFGSMinimizerStop. LBFGSMaxTorqueStop (if >0) and the no-descent-step exit apply in both modes.")
}

// LBFGSMinimizer implements the L-BFGS optimization routine, and satisfies
// the Stepper interface so it can be driven through RunWhile like Minimizer.
//
// All inner products in the two-loop recursion, the curvature test and H0k use the
// Ms-weighted metric <a,b> = Σ_i Ms_i a_i·b_i (cuda.WeightedDot*), without the cell volume V.
// V is a constant factor that cancels in every ratio the algorithm forms (rho, alpha, beta, H0k),
// so it is only applied on the host, in float64, where the line search needs true slopes.
type LBFGSMinimizer struct {
	Tolerance    float64
	MaxIter      int
	Verbose      int
	History      int // 'm' parameter in L-BFGS (default: 5)
	MaxStepAngle float64

	// --- internal state, lazily allocated on the first Step() call ---
	initialized bool

	grad, grad_old, x_old, q, s, y, searchDir *data.Slice
	s_point_vec, y_point_vec                  []*data.Slice
	rho                                       []float64 // cached 1/(y·s), computed once when each pair is inserted, indexed in parallel with s_point_vec/y_point_vec
	alpha_LFBGS                               []float64

	f, f_old, H0k, gradNorm       float64
	fBest                         float64 // lowest accepted energy of the current run, reference for the approximate-Wolfe ceiling
	fScale                        float64 // energy noise scale (max(|E|, Σ|E_i|)) at the current M, see lastEnergyScale
	eps, eps2, epsr, tolf2, tolf3 float64

	iter, globIter           int
	converged                bool
	stuck                    bool             // no descent step found at float32 resolution; declared converged (like Minimizer.stuck)
	lastDm                   fifoRing         // reported to GUI as LastErr, same convention as Minimizer
	dAlpha                   []unsafe.Pointer // mHist device scalars, alpha[i] kept resident across backward+forward
	dNumerator, dBeta, dDiff unsafe.Pointer
}

// NewLBFGSMinimizer initializes a new L-BFGS minimizer configuration.
func NewLBFGSMinimizer(tolerance float64, maxIter int, verbose int) *LBFGSMinimizer {
	return &LBFGSMinimizer{
		Tolerance:    tolerance,
		MaxIter:      maxIter,
		Verbose:      verbose,
		History:      5,
		MaxStepAngle: LBFGSMaxStepAngle,
	}
}

// EnergyAndGradient updates the magnetization, normalizes it, and calculates
// both the system energy and the gradient.
func (l *LBFGSMinimizer) EnergyAndGradient(g *data.Slice) float64 {
	// 1. Ensure we are strictly on the unit sphere
	M.normalize()

	// 2. Compute the damping torque into g
	torqueFn(g)

	// 3. FIX THE SIGN!
	// LLNoPrecess calculates the damping torque as `-m x (m x B)`.
	// This evaluates to the NEGATIVE gradient (the descent direction).
	// L-BFGS requires the POSITIVE gradient to build its Hessian properly.
	cuda.Madd2(g, g, g, -1.0, 0.0)

	// 4. Return the total system energy. minimizerEnergy (not GetTotalEnergy) does not panic on
	// a non-finite energy, so the line search can reject a bad trial point, and it records
	// lastEnergyScale for the float32 noise estimate.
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
	if l.Verbose > 2 {
		fmt.Printf("DEBUG: after fixed buffers, buf_check=%d\n", cuda.DebugBufCheckLen())
	}

	l.dAlpha = make([]unsafe.Pointer, l.History)
	for i := range l.dAlpha {
		l.dAlpha[i] = cuda.MemAlloc(cu.SIZEOF_FLOAT32)
	}
	l.dNumerator = cuda.MemAlloc(cu.SIZEOF_FLOAT32)
	l.dBeta = cuda.MemAlloc(cu.SIZEOF_FLOAT32)
	l.dDiff = cuda.MemAlloc(cu.SIZEOF_FLOAT32)
	if l.Verbose > 2 {
		fmt.Printf("DEBUG: after MemAlloc scalars, buf_check=%d\n", cuda.DebugBufCheckLen())
	}

	mHist := l.History
	l.s_point_vec = make([]*data.Slice, mHist)
	l.y_point_vec = make([]*data.Slice, mHist)
	for i := 0; i < mHist; i++ {
		l.s_point_vec[i] = cuda.Buffer(3, size)
		l.y_point_vec[i] = cuda.Buffer(3, size)
	}
	if l.Verbose > 2 {
		fmt.Printf("DEBUG: after history buffers, buf_check=%d\n", cuda.DebugBufCheckLen())
	}

	l.rho = make([]float64, mHist)
	l.alpha_LFBGS = make([]float64, mHist)
	l.eps = f32eps
	l.eps2 = math.Sqrt(l.eps)
	l.epsr = math.Pow(l.eps, 0.9)
	l.H0k = 1.0
	l.iter = 0
	l.resetRunState()
	if l.Verbose > 2 {
		fmt.Printf("DEBUG: after resetRunState, buf_check=%d\n", cuda.DebugBufCheckLen())
	}

	if l.gradNorm < (l.epsr * (1.0 + math.Abs(l.f))) {
		l.converged = true
	}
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

	if l.Verbose > 0 {
		fmt.Printf("objective function (energy)= %.24e\n", l.f)
	}

}

// fallbackStep is the last resort after a failed line search with no curvature history:
// it tries the fixed displacements from sdFallbackDisplacements along searchDir (the first
// that does not raise the energy beyond float32 noise is accepted), like Minimizer.recoverStep.
// On success M, grad, f and fScale are at the new point. On failure they are put back at the
// base point (x_old, grad_old, f_old) and it returns false: no descent step exists at
// float32 resolution.
func (l *LBFGSMinimizer) fallbackStep(baseScale float64) (moved bool, rate float64) {
	maxDirNorm := float64(cuda.MaxVecNorm(l.searchDir))
	if maxDirNorm > 0 { // zero (or NaN) direction: nothing to step along
		for _, d := range sdFallbackDisplacements {
			rate = d / maxDirNorm
			lsMoveTo(l.x_old, l.searchDir, rate)
			f := l.EnergyAndGradient(l.grad)
			if f <= l.f_old+4*f32eps*lastEnergyScale { // false for NaN
				l.f = f
				l.fScale = lastEnergyScale
				return true, rate
			}
		}
	}
	data.Copy(M.Buffer(), l.x_old)
	data.Copy(l.grad, l.grad_old)
	l.f = l.f_old
	l.fScale = baseScale
	return false, 0
}

// Step executes a single outer L-BFGS iteration: two-loop recursion, line
// search, and history update. Satisfies the Stepper interface, so it is
// driven by RunWhile exactly like the steepest-descent Minimizer.
func (l *LBFGSMinimizer) Step() {
	if !l.initialized {
		l.init()
		if l.converged {
			return
		}
	} else if l == persistentLBFGS && l.globIter == 0 {
		// First Step() of a resumed persisted run: re-sync f/grad against
		// whatever changed (B_ext, Aex, run(), ...) since the last call.
		// Curvature history (s_point_vec/y_point_vec/H0k/iter) is left
		// untouched -- that's the whole point of persistence.
		l.resetRunState()
		if l.converged {
			return
		}
	}

	ms := Msat.MSlice() // weights of the inner product and of the slope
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

	// Backward pass -- fully device-resident, zero host syncs.
	// WeightedDotInto overwrites its destination scalar (deterministic two-level reduction,
	// no atomics), so no zeroing is needed.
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
	// to the sphere at x_old. Project it, q -= (q.m) m (per cell, so independent of the metric).
	// Since g.m = 0 this leaves the slope g.q unchanged, makes the angle cap exact, keeps the trial
	// point x = m0 + alpha*s away from the origin, and is required by the Cayley curve (lsCayley).
	cuda.TangentProject(l.q, l.x_old)

	cuda.Madd2(l.searchDir, l.q, l.q, -1.0, 0.0) // searchDir = -q

	// slope0 = φ'(0) = V Σ Ms g·searchDir: the same quantity the line search uses, so the
	// descent test below and the search can't disagree. Replaces the old unweighted phiPrime0.
	slope0 := lsSlopeAt(l.grad, l.x_old, l.searchDir, ms, V, 0)
	maxDirNorm := cuda.MaxVecNorm(l.q)

	// The initial trial step. 1/|g|inf (max displacement ~1) is only a sensible guess when the direction
	// carries no length scale, i.e. it is the raw gradient: no curvature pairs (iter == 0) and H0k still at its
	// initial value 1 (set in init() and on a history reset after a failed search; after any accepted pair H0k =
	// ys/yy). Otherwise the direction -H*g already carries the scale and the natural first trial is alpha = 1.
	// So this is keyed on the history, not on globIter == 0: a resumed persistent run keeps its history (and
	// H0k) and so keeps its scale. Identical to before for non-persistent runs.
	isFirstIter := (l.iter == 0 && l.H0k == 1.0)
	if !(slope0 < 0) { // also catches NaN
		// not a descent direction: drop the curvature information and fall back to steepest descent
		data.Copy(l.q, l.grad)
		l.iter = 0
		isFirstIter = true                           // no curvature info survives this reset either
		cuda.Madd2(l.searchDir, l.q, l.q, -1.0, 0.0) // searchDir = -q
		slope0 = lsSlopeAt(l.grad, l.x_old, l.searchDir, ms, V, 0)
		maxDirNorm = l.gradNorm // q == grad after the reset, norm already known
		if l.Verbose > 2 {
			fmt.Println("descent ")
		}
	}

	var rate float64
	var info int
	baseScale := l.fScale // energy noise scale at the base point
	l.f, rate, info = l.linesearch(l.x_old, l.f, baseScale, slope0, l.grad, l.searchDir, maxDirNorm, isFirstIter, ms, V)
	if rate == 0.0 && l.Verbose > 0 {
		fmt.Println("Warning: LBFGS_Minimizer: linesearch returned rate == 0.0. This should not happen.")
	}

	// Same acceptance rule as SD_linesearch. A failed search leaves M and grad at a trial point
	// (or, for a non-finite trial, with garbage), so restore the base point before anything uses them.
	ok := rate > 0 && !math.IsNaN(l.f) && !math.IsInf(l.f, 0) &&
		(info == lsConverged || info == lsAtMaxStep || l.f < l.f_old)
	if ok {
		l.fScale = lastEnergyScale // the last evaluation was at the accepted point
	} else {
		data.Copy(M.Buffer(), l.x_old)
		data.Copy(l.grad, l.grad_old)
		l.f = l.f_old
		l.fScale = baseScale
		if l.iter > 0 {
			// The quasi-Newton direction failed: the history may describe the wrong landscape.
			// Drop it and retry from the same point as steepest descent on the next Step().
			l.iter = 0
			l.H0k = 1.0
			if l.Verbose > 0 {
				fmt.Printf("WARNING: LBFGS_Minimizer: linesearch failed (info=%d), resetting history\n", info)
			}
			return
		}
		// No curvature history to blame: fixed displacements along the steepest-descent direction.
		var moved bool
		moved, rate = l.fallbackStep(baseScale)
		if !moved {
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
	setMaxTorque(l.grad) // report to GUI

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
	setLastErr(l.lastDm.Max()) // report to GUI, same convention as Minimizer

	// dM-based stop, directly comparable to the steepest-descent Minimizer,
	// which also stops when l.lastDm.Max() < MinimizerStop.
	// Active only with LBFGSStopMode = 1. Same rule as Minimize(): the ring of per-step max|dM| must be
	// full (DmSamples steps) and its maximum at or below the threshold (LBFGSMinimizerStop, set it equal
	// to MinimizerStop to compare directly). The original commented-out version tested a single step.
	if LBFGSStopMode == 1 && l.lastDm.count >= len(l.lastDm.data) && l.lastDm.Max() <= LBFGSMinimizerStop {
		l.converged = true
	}

	if l.Verbose > 1 {
		fmt.Printf("lbfgs> %d %.24e %e %e\n", l.globIter, l.f, l.gradNorm, rate)
	}

	maxAbsM := float64(cuda.MaxVecNorm(M.Buffer()))
	//check convergence criteria: relative change in energy, relative change in magnetization, and gradient norm
	if LBFGSStopMode == 0 && ((l.f_old - l.f) < (l.Tolerance * f1)) && (maxAbsS < (l.tolf2 * (1.0 + maxAbsM))) && (l.gradNorm <= (l.tolf3 * f1)) {
		l.converged = true
	}

	// y = grad - grad_old
	cuda.Madd2(l.y, l.grad, l.grad_old, 1.0, -1.0)
	ys := cuda.WeightedDot(l.y, l.s, ms) // weighted metric (no V: cancels in rho and H0k)
	yy := cuda.WeightedDot(l.y, l.y, ms)
	ss := cuda.WeightedDot(l.s, l.s, ms)

	normY := math.Sqrt(yy)
	normS := math.Sqrt(ss)

	//check Wolfe condition: s^T y > 0
	if ys <= l.eps2*normY*normS {
		if l.Verbose > 2 {
			fmt.Printf("%d WARNING: LBFGS_Minimizer:: skipping update!\n", l.iter)
		}
	} else {
		if l.iter < mHist {
			data.Copy(l.s_point_vec[l.iter], l.s)
			data.Copy(l.y_point_vec[l.iter], l.y)
			l.rho[l.iter] = 1.0 / ys
		} else {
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
		l.H0k = ys / yy
		l.iter++
	}

	l.globIter++
	minimizeLogStep(l.grad)
	NSteps++
}

// freeBuffers releases persistent GPU buffers unconditionally. This is the
// real deallocation logic -- used for genuine cleanup (non-persisted
// instances) and for explicit reinit when History or grid size changes,
// even on the persisted instance.
func (l *LBFGSMinimizer) freeBuffers() {
	if l.Verbose > 2 {
		fmt.Printf("DEBUG: freeBuffers called, initialized=%v, buf_check_before=%d\n", l.initialized, cuda.DebugBufCheckLen())
	}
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
	if l.Verbose > 2 {
		fmt.Printf("DEBUG: freeBuffers completed, buf_check_after=%d\n", cuda.DebugBufCheckLen())
	}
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

// MinimizeLBFGS sets up the global environment, installs itself as the
// active Stepper, and drives itself via RunWhile -- identical wiring to
// Minimize(), so GUI refresh, table output, and pause/inject handling all
// come for free from runWhile.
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

	// Note: no manual resetRunState() call here anymore -- RunWhile()
	// calls stepper.Free() internally as its first action, and Step()'s
	// lazy-init logic now handles resyncing state correctly for both the
	// persisted and non-persisted cases.

	cond := func() bool {
		if !WallclockTimer(TimerStart, MinimizeWallClockTime) {
			return false
		}
		if l.globIter >= l.MaxIter {
			return false
		}
		if l.converged || l.stuck {
			return false
		}
		return true
	}

	RunWhile(cond)
	pause = true
	closeMinimizeLog()

	// like Minimize(): a run that stopped because no descent step exists counts as converged
	MinimizeConverged = l.converged || l.stuck

	if l != persistentLBFGS {
		stepper.Free()
	}

	if l.globIter >= l.MaxIter && !l.converged && l.Verbose > 0 {
		fmt.Println("WARNING : maximum number of iterations exceeded in LBFGS")
	}

	return MinimizeConverged
}

// linesearch runs the shared Moré-Thuente search along searchDir from x_old. slope0 is φ'(0) (from
// lsSlopeAt, in the same weighted metric), fScale the energy noise scale at x_old. The eval callback
// moves M along the active curve (straight or Cayley, see lsCayley), evaluates energy and gradient
// into g and returns the true slope. On return M and g are at the last evaluated step, see MTlinesearch.
func (l *LBFGSMinimizer) linesearch(x_old *data.Slice, fval, fScale, slope0 float64, g *data.Slice, searchDir *data.Slice, dirNorm float64, isFirstIter bool, ms cuda.MSlice, V float64) (newF, rate float64, info int) {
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
	newF, rate, info = MTlinesearch(fval, slope0, dirNorm, rate, eval, l.Verbose, l.MaxStepAngle, fScale, LBFGSApproxWolfeNoise, l.fBest, LBFGSApproxCeiling)
	return newF, rate, info
}

// EnergyOnly updates the magnetization and returns the system energy,
// without computing the torque/gradient. Used by Armijo backtracking,
// where rejected trial steps only need the energy to check sufficient
// decrease -- skipping torqueFn and its sign-flip madd2 on every rejection.
func (l *LBFGSMinimizer) EnergyOnly() float64 {
	M.normalize()
	return GetTotalEnergy()
}
