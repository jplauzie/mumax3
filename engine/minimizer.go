package engine

// Minimize follows the steepest descent method as per Exl et al., JAP 115, 17D118 (2014).
// Optionally uses a per-cell scalar (Jacobi/diagonal) preconditioner P:
//   search direction  t~ = P t           (t = torque, tangent to m, so t~ stays tangent)
//   BB1 step:         h = (s . P^-1 s) / (s . y)
//   BB2 step:         h = (s . y) / (y . P y)
// where s = m_new - m_old and y = (grad_new - grad_old) = k_old - k_new  (raw, unpreconditioned torques).
// With MinimizerWeightedBB every dot product a.b is replaced by sum_i Ms_i a_i.b_i, which is the
// energy-metric version of the same formulas (identical if Ms is uniform; also applies with P = 1).

import (
	"fmt"
	"time"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

var (
	DmSamples             int     = 10    // number of dm to keep for convergence check
	StopMaxDm             float64 = 1e-6  // stop minimizer if sampled dm is smaller than this
	MinimizeWallClockTime float64 = -1.0  // wall-clock time limit for minimization
	MinimizeConverged     bool            // true if minimize converged, and false if the maximum wall-clock time is reached
	MinimizePrecond       bool    = false // use diagonal preconditioner in Minimize
	MinimizeVerbose       bool    = false // log a summary line per Minimize() call (and preconditioner stats)
	MinimizeWeightedBB    bool    = false // weight the Barzilai-Borwein dot products by Ms (only matters if Ms varies)
)

func init() {
	DeclFunc("Minimize", Minimize, "Use steepest conjugate gradient method to minimize the total energy. Returns true if convergence is reached, or false if the wall-clock time limit is exceeded. The wall-clock time limit is disabled by default.")
	DeclVar("MinimizerStop", &StopMaxDm, "Stopping max dM for Minimize")
	DeclVar("MinimizerSamples", &DmSamples, "Number of max dM to collect for Minimize convergence check.")
	DeclVar("MinimizeWallClockTime", &MinimizeWallClockTime, "Wall-clock time limit (seconds) for Minimize that will interrupt the minimization if exceeded. Set to -1 (default) to disable. An interrupted minimization does not guarantee a correct solution.")
	DeclVar("MinimizerVerbose", &MinimizeVerbose, "Log a summary per Minimize() call (default false)")
	DeclVar("MinimizerWeightedBB", &MinimizeWeightedBB, "Weight the Barzilai-Borwein dot products by Ms, i.e. use the energy metric (default false). No effect if Ms is uniform.")
	DeclVar("MinimizerPrecond", &MinimizePrecond, "Use a diagonal (Jacobi) preconditioner in Minimize (default false)")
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
	k        *data.Slice // raw (unpreconditioned) torque saved to calculate time step
	lastDm   fifoRing
	h        float32
	pc       *precond    // preconditioner (point or block Jacobi). nil = disabled
	ms       cuda.MSlice // Ms, for the weighted BB dot products
	weighted bool        // use Ms-weighted dot products in the BB step size
}

func (mini *Minimizer) Step() {
	m := M.Buffer()
	size := m.Size()

	if mini.k == nil {
		mini.k = cuda.Buffer(3, size)
		torqueFn(mini.k)
	}

	k := mini.k
	h := mini.h

	// save original magnetization
	m0 := cuda.Buffer(3, size)
	defer cuda.Recycle(m0)
	data.Copy(m0, m)

	// search direction: raw torque, or preconditioned torque
	dir := k
	if mini.pc != nil {
		dir = cuda.Buffer(3, size)
		defer cuda.Recycle(dir)
		mini.pc.apply(dir, k, m, true)
	}

	// make descent
	cuda.Minimize(m, m0, dir, h)

	// calculate new torque for next step
	k0 := cuda.Buffer(3, size)
	defer cuda.Recycle(k0)
	data.Copy(k0, k)
	torqueFn(k)
	setMaxTorque(k) // report to user

	// just to make the following readable
	dm := m0
	dk := k0

	// calculate step difference of m and k
	cuda.Madd2(dm, m, m0, 1., -1.)
	cuda.Madd2(dk, k, k0, -1., 1.) // reversed due to LLNoPrecess sign

	// get maxdiff and add to list
	max_dm := cuda.MaxVecNorm(dm)
	mini.lastDm.Add(max_dm)
	setLastErr(mini.lastDm.Max()) // report maxDm to user as LastErr

	// adjust next time step
	// dot(a, b) = sum_i a_i.b_i, or sum_i Ms_i a_i.b_i with MinimizerWeightedBB (energy metric)
	var wbuf *data.Slice
	if mini.weighted {
		wbuf = cuda.Buffer(3, size)
		defer cuda.Recycle(wbuf)
	}
	dot := func(a, b *data.Slice) float32 {
		if wbuf == nil {
			return cuda.Dot(a, b)
		}
		cuda.PrecondMsMul(wbuf, a, mini.ms)
		return cuda.Dot(wbuf, b)
	}

	var nom, div float32
	if mini.pc == nil {
		if NSteps%2 == 0 {
			nom = dot(dm, dm)
			div = dot(dm, dk)
		} else {
			nom = dot(dm, dk)
			div = dot(dk, dk)
		}
	} else {
		tmp := cuda.Buffer(3, size)
		defer cuda.Recycle(tmp)
		if NSteps%2 == 0 {
			mini.pc.applyInv(tmp, dm, m) // P^-1 s
			nom = dot(dm, tmp)
			div = dot(dm, dk)
		} else {
			mini.pc.apply(tmp, dk, m, false) // P y
			nom = dot(dm, dk)
			div = dot(dk, tmp)
		}
	}
	if div != 0. {
		mini.h = nom / div
	} else { // in case of division by zero
		mini.h = 1e-4
	}

	M.normalize()

	// as a convention, time does not advance during relax
	NSteps++
}

func (mini *Minimizer) Free() {
	if mini.k != nil {
		mini.k.Free()
		mini.k = nil
	}
	// NOTE: the preconditioner (mini.pc) is deliberately NOT freed here. RunWhile() calls stepper.Free()
	// before the first step ("start from a clean state"), which would discard the
	// preconditioner. They are freed by Minimize() after the run instead.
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

	// set stepper to the minimizer
	mini := Minimizer{
		h:      1e-4,
		k:      nil,
		lastDm: FifoRing(DmSamples)}
	if MinimizePrecond {
		// built once per Minimize() call: parameters/geometry may have changed since the last call
		mini.pc = buildPrecond(M.Buffer().Size())
		defer releasePrecond(mini.pc)
	}
	if MinimizeWeightedBB {
		ms := Msat.MSlice()
		if ms.DevPtr(0) == nil {
			ms.Recycle() // uniform Ms: the weights cancel in every BB formula
		} else {
			mini.ms, mini.weighted = ms, true
			defer ms.Recycle()
		}
	}
	stepper = &mini

	cond := func() bool {
		return (mini.lastDm.count < DmSamples || mini.lastDm.Max() > StopMaxDm) && WallclockTimer(TimerStart, MinimizeWallClockTime)
	}

	n0 := NSteps
	RunWhile(cond)
	pause = true
	// if the loop ended because of convergence, then MinimizeConverged is true. If the loop ended because of wall-clock time, then MinimizeConverged is false.
	MinimizeConverged = !(mini.lastDm.count < DmSamples || mini.lastDm.Max() > StopMaxDm)
	if MinimizeVerbose {
		blk := -1
		if mini.pc != nil {
			blk = mini.pc.block
		}
		util.Log(fmt.Sprintf("minimize[v7]: precond=%v block=%d weightedBB=%v steps=%d converged=%v final h=%g lastDm=%g",
			mini.pc != nil, blk, mini.weighted, NSteps-n0, MinimizeConverged, mini.h, mini.lastDm.Max()))
	}
	stepper.Free()
	return MinimizeConverged
}
