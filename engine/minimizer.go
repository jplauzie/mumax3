package engine

// Minimize follows the steepest descent method as per Exl et al., JAP 115, 17D118 (2014).
// Optionally the search direction is preconditioned with a multigrid V-cycle (minimize_mg.go).

import (
	"math"
	"time"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

var (
	DmSamples             int     = 10   // number of dm to keep for convergence check
	StopMaxDm             float64 = 1e-6 // stop minimizer if sampled dm is smaller than this
	MinimizeWallClockTime float64 = -1.0 // wall-clock time limit for minimization
	MinimizeConverged     bool           // true if minimize converged, and false if the maximum wall-clock time is reached
)

func init() {
	DeclFunc("Minimize", Minimize, "Use steepest conjugate gradient method to minimize the total energy. Returns true if convergence is reached, or false if the wall-clock time limit is exceeded. The wall-clock time limit is disabled by default.")
	DeclVar("MinimizerStop", &StopMaxDm, "Stopping max dM for Minimize")
	DeclVar("MinimizerSamples", &DmSamples, "Number of max dM to collect for Minimize convergence check.")
	DeclVar("MinimizeWallClockTime", &MinimizeWallClockTime, "Wall-clock time limit (seconds) for Minimize that will interrupt the minimization if exceeded. Set to -1 (default) to disable. An interrupted minimization does not guarantee a correct solution.")
}

// fixed length FIFO. Items can be added but not removed
type fifoRing struct {
	count int
	tail  int // index to put next item. Will loop to 0 after exceeding length
	data  []float64
}

func FifoRing(length int) fifoRing {
	return fifoRing{data: make([]float64, length)}
}

func (r *fifoRing) Add(item float64) {
	r.data[r.tail] = item
	r.count++
	r.tail = (r.tail + 1) % len(r.data)
	if r.count > len(r.data) {
		r.count = len(r.data)
	}
}

func (r *fifoRing) Max() float64 {
	max := r.data[0]
	for i := 1; i < r.count; i++ {
		if r.data[i] > max {
			max = r.data[i]
		}
	}
	return max
}

type Minimizer struct {
	k      *data.Slice // raw torque saved to calculate time step
	p      *data.Slice // preconditioned, tangent search direction (nil if no preconditioner)
	mg     *cuda.MG    // multigrid preconditioner (nil if disabled)
	lastDm fifoRing
	h      float32
	nstep  int // steps taken in this Minimize() call (for debug output)
}

func (mini *Minimizer) Step() {
	m := M.Buffer()
	size := m.Size()

	if mini.k == nil {
		mini.k = cuda.Buffer(3, size)
		torqueFn(mini.k)
		if mini.mg != nil {
			mini.p = cuda.Buffer(3, size)
			mini.mg.Apply(mini.p, mini.k, m)
		}
	}

	k := mini.k
	h := mini.h

	// search direction: the preconditioned torque if available, else the torque itself
	dir := k
	if mini.p != nil {
		dir = mini.p
	}

	// save original magnetization
	m0 := cuda.Buffer(3, size)
	defer cuda.Recycle(m0)
	data.Copy(m0, m)

	// make descent
	cuda.Minimize(m, m0, dir, h)

	// calculate new torque for next step
	k0 := cuda.Buffer(3, size)
	defer cuda.Recycle(k0)
	data.Copy(k0, k)
	var p0 *data.Slice
	if mini.p != nil {
		p0 = cuda.Buffer(3, size)
		defer cuda.Recycle(p0)
		data.Copy(p0, mini.p)
	}
	torqueFn(k)
	setMaxTorque(k) // report the unpreconditioned torque to user

	if mini.mg != nil {
		// Rebuild sigma/hierarchy once early (the start state often has m.B_eff far from its
		// converged value) and then every MGRefresh steps if set. Uses the per-call step counter.
		refresh := MGRefreshFirst > 0 && mini.nstep == MGRefreshFirst
		if MGRefresh > 0 && mini.nstep > 0 && mini.nstep%MGRefresh == 0 {
			refresh = true
		}
		if refresh {
			if err := setupMultigrid(mini.mg); err != nil {
				panic(err)
			}
		}
		mini.mg.Apply(mini.p, k, m)
	}

	// just to make the following readable
	dm := m0
	dk := k0

	// calculate step difference of m and k
	cuda.Madd2(dm, m, m0, 1., -1.)
	var sk0 float32
	if mini.p != nil {
		sk0 = cuda.Dot(dm, k0) // s . g_old, needed for the metric-consistent BB1 (before k0 is overwritten)
	}
	cuda.Madd2(dk, k, k0, -1., 1.) // reversed due to LLNoPrecess sign
	var dp *data.Slice
	if mini.p != nil {
		dp = p0
		cuda.Madd2(dp, mini.p, p0, -1., 1.) // P y, same sign convention as dk
	}

	// get maxdiff and add to list
	max_dm := cuda.MaxVecNorm(dm)
	mini.lastDm.Add(max_dm)
	setLastErr(mini.lastDm.Max()) // report maxDm to user as LastErr

	// adjust next time step
	//   plain:          BB1 = s.s / s.y,           BB2 = s.y / y.y
	//   preconditioned: BB1 = s.P^-1 s / s.y,      BB2 = s.y / y.P y
	// with P^-1 s ~ h * g_old (since s ~ h * P g_old) and P y ~ p_old - p_new.
	var nom, div float32
	if NSteps%2 == 0 {
		if mini.p != nil {
			nom = h * sk0
		} else {
			nom = cuda.Dot(dm, dm)
		}
		div = cuda.Dot(dm, dk)
	} else {
		nom = cuda.Dot(dm, dk)
		if mini.p != nil {
			div = cuda.Dot(dk, dp)
		} else {
			div = cuda.Dot(dk, dk)
		}
	}
	if div != 0. {
		mini.h = nom / div
	} else { // in case of division by zero
		mini.h = 1e-4
	}

	// Safeguards for the preconditioned path (the plain path is left untouched).
	// Negative BB steps are kept by default, as in the original method.
	//  - MGPositiveStep (off by default): replace a non-positive BB step by 2|h|. A heuristic,
	//    not a guarantee: s.y <= 0 only says the secant curvature along the step is <= 0.
	//  - MGAbsStep (off by default): replace a negative BB step by its absolute value |nom/div|.
	//    Signed BB is a root finder for the gradient: with negative curvature it steps towards saddles and maxima.
	//  - cap on the rotation per step: |h| * max|p| <= MGMaxRotation (sign preserved).
	if mini.p != nil {
		hn := mini.h
		if math.IsNaN(float64(hn)) || math.IsInf(float64(hn), 0) {
			hn = h
		}
		if !(hn > 0) {
			switch {
			case MGAbsStep && hn < 0:
				// keep the size of the BB step, but always descend (|nom/div|)
				hn = -hn
			case MGPositiveStep || MGAbsStep:
				hn = 2 * float32(math.Abs(float64(h)))
			}
		}
		if pm := cuda.MaxVecNorm(mini.p); pm > 0 && MGMaxRotation > 0 {
			hmax := float32(MGMaxRotation / pm)
			if hn > hmax {
				hn = hmax
			} else if hn < -hmax {
				hn = -hmax
			}
		}
		mini.h = hn
	}

	// optional debug output of the step-size history (both plain and preconditioned)
	if (MGDebugSteps > 0 && mini.nstep < MGDebugSteps) || (MGDebugEvery > 0 && mini.nstep%MGDebugEvery == 0) {
		util.Log("minimize dbg: mg", mini.p != nil, "step", mini.nstep, "h_used", h, "h_next", mini.h,
			"max|dm|", max_dm, "max|torque|", LastTorque, "nom", nom, "div", div)
	}
	mini.nstep++

	M.normalize()

	// as a convention, time does not advance during relax
	NSteps++
}

// Free releases the per-run state (torque and search direction) so the next Step starts clean.
// RunWhile calls this before the first step, so it must NOT release the multigrid
// preconditioner; that is freed once at the end of Minimize().
func (mini *Minimizer) Free() {
	if mini.k != nil {
		mini.k.Free()
		mini.k = nil
	}
	if mini.p != nil {
		mini.p.Free()
		mini.p = nil
	}
}

// helper function that returns false if the wall clock time limit is exceeded. If the wall-clock time is negative, this function always returns true.
func WallclockTimer(start time.Time, WallClockTime float64) bool {
	if WallClockTime < 0 {
		return true
	}
	if WallClockTime == 0 {
		return false
	}
	return time.Since(start) < time.Duration(WallClockTime*float64(time.Second))
}

func Minimize() bool {

	// if wall-clock time is zero, skip minimization entirely (zero steps), and don't change any settings
	MinimizeConverged = false
	TimerStart := time.Now()
	if MinimizeWallClockTime == 0 {
		MinimizeConverged = false
		return MinimizeConverged
	}

	Refer("exl2014")
	SanityCheck()
	// Save the settings we are changing...
	prevType := solvertype
	prevFixDt := FixDt
	prevPrecess := Precess
	t0 := Time

	relaxing = true // disable temperature noise

	// ...to restore them later
	defer func() {
		SetSolver(prevType)
		FixDt = prevFixDt
		Precess = prevPrecess
		Time = t0

		relaxing = false
	}()

	Precess = false // disable precession for torque calculation
	// remove previous stepper
	if stepper != nil {
		stepper.Free()
	}

	// optional multigrid preconditioner (built after Precess/relaxing are set, since
	// sigma is derived from the effective field)
	var mg *cuda.MG
	if MinimizeMG {
		mg = newMultigrid()
	}

	// set stepper to the minimizer
	mini := Minimizer{
		h:      1e-4,
		k:      nil,
		mg:     mg,
		lastDm: FifoRing(DmSamples)}
	stepper = &mini

	cond := func() bool {
		return (mini.lastDm.count < DmSamples || mini.lastDm.Max() > StopMaxDm) && WallclockTimer(TimerStart, MinimizeWallClockTime)
	}

	RunWhile(cond)
	pause = true
	// if the loop ended because of convergence, then MinimizeConverged is true. If the loop ended because of wall-clock time, then MinimizeConverged is false.
	MinimizeConverged = !(mini.lastDm.count < DmSamples || mini.lastDm.Max() > StopMaxDm)
	stepper.Free()
	if mg != nil {
		mg.Free()
	}
	return MinimizeConverged
}
