package engine

// Minimize follows the steepest descent method as per Exl et al., JAP 115, 17D118 (2014).
// Optionally uses a per-cell scalar (Jacobi/diagonal) preconditioner P:
//   search direction  t~ = P t           (t = torque, tangent to m, so t~ stays tangent)
//   BB1 step:         h = (s . P^-1 s) / (s . y)
//   BB2 step:         h = (s . y) / (y . P y)
// where s = m_new - m_old and y = (grad_new - grad_old) = k_old - k_new  (raw, unpreconditioned torques).
// With MinimizerWeightedBB every dot product a.b is replaced by sum_i Ms_i a_i.b_i, which is the
// energy-metric version of the same formulas (identical if Ms is uniform; also applies with P = 1).
// With MinimizerBB1Torque the BB1 numerator s.P^-1 s is replaced by h*(s.k_old) (since s ~ h P k_old),
// which needs no P^-1 and is consistent for any P (block, overlapping tilings, tensor).

import (
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

var (
	DmSamples              int     = 10    // number of dm to keep for convergence check
	StopMaxDm              float64 = 1e-6  // stop minimizer if sampled dm is smaller than this
	MinimizeWallClockTime  float64 = -1.0  // wall-clock time limit for minimization
	MinimizeConverged      bool            // true if minimize converged, and false if the maximum wall-clock time is reached
	MinimizePrecond        bool    = false // use diagonal preconditioner in Minimize
	MinimizeVerbose        bool    = false // log a summary line per Minimize() call (and preconditioner stats)
	MinimizeWeightedBB     bool    = false // weight the Barzilai-Borwein dot products by Ms (only matters if Ms varies)
	MinimizeBBSafeguard    bool    = false // if the Barzilai-Borwein step size is not positive and finite, keep the previous one
	MinimizeBB2Only        bool    = false // use the BB2 step size on every step (needs P only, not P^-1)
	MinimizeBB1Torque      bool    = true  // BB1 numerator from h*(s.k_old) instead of s.P^-1 s (no P^-1 needed; consistent for any P). Needed with MinimizerPrecondOverlap: the averaged P^-1 is only approximate and stalled in tests
	MinimizeBBNegAbs       bool    = false // if the BB step size is negative, use its absolute value (downhill step; the trust region bounds it)
	MinimizeBB1Scale       float64 = 1     // experiment: multiply the BB1 numerator by this factor (1 = off)
	MinimizeBB1Exact       int     = 0     // >0: BB1 numerator from the exact tangent-space P^-1 (PCG with this many iterations); 0 = use BB1Torque / the averaged P^-1
	MinimizeBB1Compare     bool    = false // diagnostic: on every BB1 step also compute the exact numerator (8 PCG iterations) and log how far the other variants are from it
	MinimizeBBGuard        bool    = false // guard against pathological negative BB steps (too large or too frequent), relative to the solver's own step history
	MinimizeBBGuardAbs     bool    = false // guard: replace a rejected negative step by |h| (curvature-scaled, downhill) instead of the typical positive step
	MinimizeBBNegScale     float64 = 10    // guard: a negative step is only used if |h| <= scale * (median of the recent positive BB steps); <= 0 disables this test
	MinimizeBBNegBudget    int     = 2     // guard: at most this many negative steps are used within the last MinimizerBBNegWindow steps; < 0 disables this test
	MinimizeBBNegWindow    int     = 50    // guard: window length (steps) of the negative-step budget
	MinimizeBBAdaptive     bool    = false // adaptive BB (Zhou, Gao, Dai 2006) instead of alternating BB1/BB2: BB1 only if cos^2(s,y) >= kappa and s.y > 0, else BB2 (bounded)
	MinimizeBBKappa        float64 = 0.5   // switching threshold of MinimizerBBAdaptive
	MinimizeBBNegMax       bool    = false // if the BB step is not positive (negative curvature): next step goes to the trust-region boundary along the descent direction (needs MinimizerMaxStep > 0)
	MinimizeBB2ProjectY    bool    = false // BB2 only: project y onto m_new before forming y.P y in tensor mode (experimental; the scalar path never does)
	MinimizeTraceStability bool    = false // diagnostic: classify every next step by h*(y.P y)/(s.y) against MinimizerStabilityLimit (or s.y <= 0) and count how often it is followed by a rotation > 0.5 (one extra P application per step)
	MinimizeStabLimit      float64 = 2     // MinimizerTraceStability: steepest descent is unstable along modes with h*lambda > 2
	MinimizeTraceEvents    int     = 0     // >0: track events (non-positive BB step, or one > MinimizerEventBig x the typical step) and what happens in the 20 steps after them; log the first N events of every call; statistics in MinimizerStats() (diagnostic, adds a few reductions per step)
	MinimizeEventBig       float64 = 100   // MinimizerTraceEvents: a BB step larger than this times the typical positive step also counts as an event
	MinimizeTraceEvery     int     = 0     // log every N-th step of every call: maxDm, max torque and a cumulative energy proxy (diagnostic)
	MinimizeTraceBig       float64 = 0     // log every step whose max|dm| exceeds this (diagnostic)
	MinimizeTraceFirst     int     = 0     // log the first N steps of every Minimize() call (to compare runs step by step)
	MinimizeTrace          int     = 0     // log N steps before and after the first non-positive BB step size of a call
	MinimizeMaxStep        float64 = 0     // if > 0: limit |h|*max|direction| (about the largest rotation per step, in radians) to this value
)

func init() {
	DeclFunc("Minimize", Minimize, "Use steepest conjugate gradient method to minimize the total energy. Returns true if convergence is reached, or false if the wall-clock time limit is exceeded. The wall-clock time limit is disabled by default.")
	DeclVar("MinimizerStop", &StopMaxDm, "Stopping max dM for Minimize")
	DeclVar("MinimizerSamples", &DmSamples, "Number of max dM to collect for Minimize convergence check.")
	DeclVar("MinimizeWallClockTime", &MinimizeWallClockTime, "Wall-clock time limit (seconds) for Minimize that will interrupt the minimization if exceeded. Set to -1 (default) to disable. An interrupted minimization does not guarantee a correct solution.")
	DeclVar("MinimizerVerbose", &MinimizeVerbose, "Log a summary per Minimize() call (default false)")
	DeclVar("MinimizerBB2Only", &MinimizeBB2Only, "Use the BB2 step size on every step instead of alternating BB1/BB2 (default false)")
	DeclVar("MinimizerBB1Torque", &MinimizeBB1Torque, "With a preconditioner, compute the BB1 numerator as h*(s.k_old) instead of s.P^-1 s, which needs no P^-1 (default true). With MinimizerPrecondOverlap the averaged P^-1 is only approximate, and turning this off made Minimize stall in tests.")
	DeclVar("MinimizerBBNegAbs", &MinimizeBBNegAbs, "Replace a negative Barzilai-Borwein step by its absolute value, so negative curvature gives a (large, trust-region-limited) downhill step instead of an uphill one (default false). Use with MinimizerMaxStep > 0.")
	DeclVar("MinimizerBB1Scale", &MinimizeBB1Scale, "Experiment: multiply the BB1 numerator by this factor, i.e. scale every BB1 step (default 1 = off)")
	DeclVar("MinimizerBB1Exact", &MinimizeBB1Exact, "With a preconditioner: compute the BB1 numerator s.P^-1 s with the exact tangent-space inverse of the search-direction operator, by this many PCG iterations (0 = off, default). Costs several P applications per BB1 step.")
	DeclVar("MinimizerBB1Compare", &MinimizeBB1Compare, "Diagnostic: on every BB1 step also compute the exact BB1 numerator and accumulate how far the torque-based and averaged-P^-1 numerators are from it; shown by MinimizerStats() (default false)")
	DeclVar("MinimizerBBGuard", &MinimizeBBGuard, "Guard against pathological negative Barzilai-Borwein steps: a negative step is kept only if it is not much larger than the recent typical positive step (MinimizerBBNegScale) and if fewer than MinimizerBBNegBudget negative steps were used in the last MinimizerBBNegWindow steps. A rejected negative step is replaced by the typical positive step. Isolated, moderate negative steps are left alone (default false)")
	DeclVar("MinimizerBBGuardAbs", &MinimizeBBGuardAbs, "MinimizerBBGuard: replace a rejected negative step by its absolute value instead of by the typical positive step (default false)")
	DeclVar("MinimizerBBNegScale", &MinimizeBBNegScale, "MinimizerBBGuard: a negative step is used only if |h| <= scale * median(recent positive steps) (default 10; <= 0 disables the test)")
	DeclVar("MinimizerBBNegBudget", &MinimizeBBNegBudget, "MinimizerBBGuard: maximum number of negative steps used within the last MinimizerBBNegWindow steps (default 2; < 0 disables the test)")
	DeclVar("MinimizerBBNegWindow", &MinimizeBBNegWindow, "MinimizerBBGuard: window length in steps for MinimizerBBNegBudget (default 50)")
	DeclVar("MinimizerBBAdaptive", &MinimizeBBAdaptive, "Adaptive Barzilai-Borwein step (Zhou, Gao, Dai 2006) instead of alternating BB1/BB2. BB1 = (s.P^-1 s)/(s.y) is used only if s.y > 0 and cos^2(s,y) = BB2/BB1 >= MinimizerBBKappa, otherwise BB2 = (s.y)/(y.P y). BB2 is bounded by Cauchy-Schwarz, so no step-size cap is needed. Costs one P application per step (default false)")
	DeclVar("MinimizerBBKappa", &MinimizeBBKappa, "Threshold on cos^2(s,y) for MinimizerBBAdaptive: below it BB2 is used instead of BB1 (default 0.5)")
	DeclVar("MinimizerBBNegMax", &MinimizeBBNegMax, "If the Barzilai-Borwein step is not positive (negative curvature along the step), take a step to the trust-region boundary MinimizerMaxStep along the descent direction instead. Needs MinimizerMaxStep > 0; takes priority over MinimizerBBNegAbs (default false)")
	DeclFunc("MinimizerStats", PrintMinimizerStats, "Log cumulative Minimize() statistics since the last reset (calls, steps, non-converged calls, negative-step counters)")
	DeclFunc("MinimizerStatsReset", ResetMinimizerStats, "Reset the cumulative Minimize() statistics")
	DeclFunc("MinimizerUnconverged", func() int { return minStats.unconverged }, "Number of Minimize() calls that hit the wall-clock limit since the last MinimizerStatsReset()")
	DeclVar("MinimizerBB2ProjectY", &MinimizeBB2ProjectY, "BB2 with the per-component (tensor) preconditioner: project y perpendicular to m before y.P y (default false, which matches the scalar path)")
	DeclVar("MinimizerTraceStability", &MinimizeTraceStability, "Diagnostic: classify every step before it is taken by the ratio h*(y.P y)/(s.y) (a lower bound of h*lambda_max; steepest descent is unstable above 2) or s.y <= 0, and count how often each class is followed by a rotation > 0.5 rad. Costs one extra P application per step. Totals in MinimizerStats(). Default false")
	DeclVar("MinimizerStabilityLimit", &MinimizeStabLimit, "MinimizerTraceStability: ratio above which a step counts as predicted unstable (default 2)")
	DeclVar("MinimizerTraceEvents", &MinimizeTraceEvents, "Diagnostic: track events (a non-positive BB step, or one larger than MinimizerEventBig times the typical positive step) and the 20 steps after each: rotation (max|dm|), max torque, energy-proxy rise, run of non-positive steps. Logs the first N events per Minimize() call; totals in MinimizerStats(). 0 = off (default)")
	DeclVar("MinimizerEventBig", &MinimizeEventBig, "MinimizerTraceEvents: a BB step larger than this times the typical positive step is an event (default 100)")
	DeclVar("MinimizerTraceEvery", &MinimizeTraceEvery, "Log every N-th step of every Minimize() call with max|dm|, max torque and a cumulative energy proxy -1/2 sum (k_old+k_new).s (arbitrary units, not weighted by Ms; resets each call). Default 0 = off")
	DeclVar("MinimizerTraceBig", &MinimizeTraceBig, "Log every step whose max|dm| exceeds this value (default 0 = off)")
	DeclVar("MinimizerTraceFirst", &MinimizeTraceFirst, "Log the first N steps (h used, nom, div, new h, maxDm) of every Minimize() call, to compare two runs step by step (default 0 = off)")
	DeclVar("MinimizerTraceSteps", &MinimizeTrace, "Keep the last N steps and log them, plus the next N, when the first non-positive BB step size of a Minimize() call occurs (default 0 = off)")
	DeclVar("MinimizerMaxStep", &MinimizeMaxStep, "If > 0, limit the step so that |h|*max|direction| (about the largest rotation angle per step in radians) does not exceed this value; the sign of h is kept (default 0 = off)")
	DeclVar("MinimizerBBSafeguard", &MinimizeBBSafeguard, "Keep the previous step size when the Barzilai-Borwein step is not positive and finite (default false)")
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

// One step of the step-size history, for MinimizerTraceSteps.
type stepRec struct {
	n               int
	h, nom, div, hn float32
	dm              float64
}

func (r stepRec) String() string {
	return fmt.Sprintf("trace step %d: h_used=%g nom=%g div=%g h_new=%g maxDm=%g", r.n, r.h, r.nom, r.div, r.hn, r.dm)
}

// Cumulative statistics over all Minimize() calls since the last reset.
type minimizeStats struct {
	calls, steps, unconverged int
	callsNegH                 int // calls with at least one non-positive BB step
	negH, negNom, negCurv     int
	noDesc, noDescW, capped   int // noDesc/noDescW are only counted with MinimizerVerbose
	hMax                      float32

	// MinimizerBBGuard
	negUsed, guardBig, guardMany int

	// MinimizerTraceStability: [0] = predicted stable, [1] = predicted unstable
	stabN, stabBig  [2]int
	stabR4, stabR10 int

	// step rotation counters and runs of non-positive BB steps (always on)
	nDm01, nDm05, nDm10, maxStreak int

	// MinimizerTraceEvents: statistics over events (non-positive BB step / huge positive step)
	evNegN, evBigN, evBad                            int
	evNegDmSum, evNegDmMax, evNegTorSum, evNegTorMax float64
	evBigDmSum, evBigDmMax, evBigTorSum, evBigTorMax float64
	evNegStreakMax                                   int

	// MinimizerBB1Compare: numerator / exact numerator over BB1 steps
	cmpN, cmpAM15, cmpT15                        int // steps; steps where the averaged-P^-1 / torque numerator is >1.5x or <1/1.5 of the exact one
	cmpAMsum, cmpAMmax, cmpTsum, cmpTmax, cmpRel float64
}

var minStats minimizeStats

func ResetMinimizerStats() { minStats = minimizeStats{} }

func PrintMinimizerStats() {
	s := minStats
	util.Log(fmt.Sprintf("step rotation: steps with max|dm| > 0.1: %d, > 0.5: %d, > 1.0: %d | longest run of consecutive non-positive BB steps: %d", s.nDm01, s.nDm05, s.nDm10, s.maxStreak))
	if s.stabN[0]+s.stabN[1] > 0 {
		pc := func(a, b int) float64 {
			if b == 0 {
				return 0
			}
			return 100 * float64(a) / float64(b)
		}
		util.Log(fmt.Sprintf("stability (ratio h*y.Py/s.y > %g, or s.y <= 0): predicted unstable: %d steps, %d followed by rotation > 0.5 (%.3g%%) | predicted stable: %d steps, %d followed by rotation > 0.5 (%.3g%%) | steps with ratio > 4: %d, > 10: %d",
			MinimizeStabLimit, s.stabN[1], s.stabBig[1], pc(s.stabBig[1], s.stabN[1]), s.stabN[0], s.stabBig[0], pc(s.stabBig[0], s.stabN[0]), s.stabR4, s.stabR10))
	}
	if s.evNegN > 0 {
		n := float64(s.evNegN)
		util.Log(fmt.Sprintf("events (non-positive BB step): n=%d, mean window maxDm=%.3g (max %.3g), mean window max torque=%.3g (max %.3g), longest run=%d", s.evNegN, s.evNegDmSum/n, s.evNegDmMax, s.evNegTorSum/n, s.evNegTorMax, s.evNegStreakMax))
	}
	if s.evBigN > 0 {
		n := float64(s.evBigN)
		util.Log(fmt.Sprintf("events (BB step > %g x typical): n=%d, mean window maxDm=%.3g (max %.3g), mean window max torque=%.3g (max %.3g)", MinimizeEventBig, s.evBigN, s.evBigDmSum/n, s.evBigDmMax, s.evBigTorSum/n, s.evBigTorMax))
	}
	if s.evNegN+s.evBigN > 0 {
		util.Log(fmt.Sprintf("events whose window max|dm| exceeded 0.5 (cells rotated by > ~29 degrees): %d of %d", s.evBad, s.evNegN+s.evBigN))
	}
	if MinimizeBBGuard {
		util.Log(fmt.Sprintf("bb guard: negative steps kept=%d, replaced because too large=%d, replaced because too many=%d", s.negUsed, s.guardBig, s.guardMany))
	}
	if s.cmpN > 0 {
		n := float64(s.cmpN)
		util.Log(fmt.Sprintf("bb1 numerators vs exact (n=%d BB1 steps): averaged P^-1 / exact: mean=%.4g max=%.4g, off by >1.5x: %d | torque h*s.k / exact: mean=%.4g max=%.4g, off by >1.5x: %d | worst PCG relative residual %.2g",
			s.cmpN, s.cmpAMsum/n, s.cmpAMmax, s.cmpAM15, s.cmpTsum/n, s.cmpTmax, s.cmpT15, s.cmpRel))
	}
	util.Log(fmt.Sprintf("minimizer stats: calls=%d steps=%d unconverged=%d | calls with non-positive BB step=%d | negH=%d negNom=%d negCurv=%d noDescent=%d noDescentW=%d capped=%d maxH=%g",
		s.calls, s.steps, s.unconverged, s.callsNegH, s.negH, s.negNom, s.negCurv, s.noDesc, s.noDescW, s.capped, s.hMax))
}

// What happens in the window after one event (MinimizerTraceEvents).
type evRec struct {
	step                                    int
	hRaw, typ                               float32
	neg                                     bool // non-positive BB step (otherwise: huge positive step)
	tor0, e0, firstDm, maxDm, maxTor, eRise float64
	remain, nUpd, streak, nTrig             int
	inStreak                                bool
}

type Minimizer struct {
	k                                            *data.Slice // raw (unpreconditioned) torque saved to calculate time step
	lastDm                                       fifoRing
	h                                            float32
	pc                                           *precond    // preconditioner (point or block Jacobi). nil = disabled
	ms                                           cuda.MSlice // Ms, for the weighted BB dot products
	weighted                                     bool        // use Ms-weighted dot products in the BB step size
	nNeg                                         int         // number of steps whose BB step size was not positive and finite
	hMax                                         float32     // largest BB step size
	nCap                                         int         // number of steps shortened by MinimizerMaxStep
	nNegNom                                      int         // BB1 steps with nom <= 0 (the numerator must be positive: a metric bug)
	nNegCurv                                     int         // steps with s.y <= 0 (negative curvature, or noise): div on BB1 steps, nom on BB2 steps
	nNoDesc                                      int         // steps where <k, dir> <= 0 (Euclidean) (direction is not a descent direction)
	nNoDescW                                     int         // steps where <k, Ms dir> <= 0 (energy metric; only counted with MinimizerWeightedBB)
	cmpN, cmpAM15, cmpT15                        int         // see minimizeStats
	cmpAMsum, cmpAMmax, cmpTsum, cmpTmax, cmpRel float64
	hHist                                        []float32 // recent positive BB step sizes (MinimizerBBGuard)
	negRing                                      []bool    // for the last MinimizerBBNegWindow steps: was the step used negative?
	negPos                                       int
	negCnt                                       int // negative steps used within the window
	nNegUsed, nGuardBig, nGuardMany              int
	stabValid, prevUnstable                      bool
	stabN, stabBig                               [2]int
	stabR4, stabR10                              int
	evOpen                                       bool
	ev                                           evRec
	evLines                                      int
	streak, maxStreak, nDm01, nDm05, nDm10       int
	eProxy                                       float64   // cumulative trapezoid energy estimate within this call (MinimizerTraceEvery)
	negMax                                       bool      // next step goes to the trust-region boundary (MinimizerBBNegMax)
	nStep                                        int       // steps taken in this call (for MinimizerTraceSteps)
	ring                                         []stepRec // the last MinimizerTraceSteps steps
	onset                                        bool      // the first non-positive step size has occurred
	traceAfter                                   int       // steps still to log after the onset
}

// Median of the recent positive BB step sizes: the solver's own typical step scale (0 if there is none yet).
func (mini *Minimizer) hTypical() float32 {
	n := len(mini.hHist)
	if n == 0 {
		return 0
	}
	c := make([]float32, n)
	copy(c, mini.hHist)
	sort.Slice(c, func(i, j int) bool { return c[i] < c[j] })
	return c[n/2]
}

// MinimizerBBGuard: replace a pathological negative BB step by the typical positive step. Pathological means
// much larger than the recent typical step (|h| > MinimizerBBNegScale * typical), non-finite, or one more negative
// step than the budget allows within the recent window. Isolated moderate negative steps are kept. Everything is
// relative to the solver's own step history, so there is no absolute step-size scale to tune per problem.
func (mini *Minimizer) guardNegative(hPrev float32) {
	if !MinimizeBBGuard {
		return
	}
	h := mini.h
	nonFinite := h != h || math.IsInf(float64(h), 0)
	neg := h < 0 || nonFinite
	if neg {
		ref := mini.hTypical()
		tooBig := nonFinite || (MinimizeBBNegScale > 0 && ref > 0 && -float64(h) > MinimizeBBNegScale*float64(ref))
		tooMany := MinimizeBBNegBudget >= 0 && mini.negCnt >= MinimizeBBNegBudget
		if tooBig || tooMany {
			if tooBig {
				mini.nGuardBig++
			} else {
				mini.nGuardMany++
			}
			rep := ref
			if (MinimizeBBGuardAbs || ref <= 0) && !nonFinite {
				rep = -h // curvature-scaled; also used when there is no step history yet (a tiny fixed step could fake convergence)
			}
			if rep <= 0 {
				rep = hPrev
			}
			if rep <= 0 {
				rep = 1e-4
			}
			mini.h = rep
			neg = false
		}
	}
	// window of negative steps actually used
	w := MinimizeBBNegWindow
	if w < 1 {
		w = 1
	}
	if len(mini.negRing) != w {
		mini.negRing = make([]bool, w)
		mini.negPos = 0
		mini.negCnt = 0
	}
	if mini.negRing[mini.negPos] {
		mini.negCnt--
	}
	mini.negRing[mini.negPos] = neg
	if neg {
		mini.negCnt++
		mini.nNegUsed++
	}
	mini.negPos = (mini.negPos + 1) % w
}

// MinimizerTraceStability: classify the step that is about to be taken (mini.h) by h*(y.P y)/(s.y), a lower bound of
// h*lambda_max, and relate the classification made before the previous step to how far that step rotated.
func (mini *Minimizer) noteStability(maxDm float64, sy, yy float32) {
	if mini.stabValid {
		c := 0
		if mini.prevUnstable {
			c = 1
		}
		mini.stabN[c]++
		if maxDm > 0.5 {
			mini.stabBig[c]++
		}
	}
	r := math.Inf(1) // s.y <= 0 (negative curvature) counts as unstable
	if sy > 0 && yy > 0 {
		r = math.Abs(float64(mini.h)) * float64(yy) / float64(sy)
	}
	if r > 4 {
		mini.stabR4++
	}
	if r > 10 {
		mini.stabR10++
	}
	mini.prevUnstable = r > MinimizeStabLimit
	mini.stabValid = true
}

// Records the raw BB step size for the typical-step history and the run of consecutive non-positive steps.
func (mini *Minimizer) noteStep(hRaw float32) {
	if hRaw > 0 && !math.IsInf(float64(hRaw), 0) {
		mini.hHist = append(mini.hHist, hRaw)
		if len(mini.hHist) > 16 {
			mini.hHist = mini.hHist[1:]
		}
	}
	if hRaw <= 0 || hRaw != hRaw {
		mini.streak++
		if mini.streak > mini.maxStreak {
			mini.maxStreak = mini.streak
		}
	} else {
		mini.streak = 0
	}
}

// MinimizerTraceEvents: follow what happens in the 20 steps after an event (a non-positive BB step, or one larger
// than MinimizerEventBig times the typical positive step): how far the magnetization rotates, how large the torque
// gets, how far the energy proxy rises and how long the run of non-positive steps lasts. hRaw is the BB estimate
// made at the end of this step (it is used by the next one); maxDm and k belong to the step just taken.
func (mini *Minimizer) trackEvents(hRaw float32, maxDm float64, k *data.Slice) {
	if MinimizeTraceEvents <= 0 {
		return
	}
	typ := mini.hTypical()
	nonPos := hRaw <= 0 || hRaw != hRaw
	big := !nonPos && typ > 0 && float64(hRaw) > MinimizeEventBig*float64(typ)
	trig := nonPos || big
	if !mini.evOpen {
		if !trig {
			return
		}
		mini.evOpen = true
		mini.ev = evRec{step: mini.nStep, hRaw: hRaw, typ: typ, neg: nonPos, e0: mini.eProxy, remain: 20, inStreak: nonPos}
		if nonPos {
			mini.ev.streak = 1
		}
		mini.ev.tor0 = float64(cuda.MaxVecNorm(k))
		return
	}
	e := &mini.ev
	if e.nUpd == 0 {
		e.firstDm = maxDm
	}
	e.nUpd++
	e.maxDm = math.Max(e.maxDm, maxDm)
	e.maxTor = math.Max(e.maxTor, float64(cuda.MaxVecNorm(k)))
	e.eRise = math.Max(e.eRise, mini.eProxy-e.e0)
	if e.inStreak {
		if nonPos {
			e.streak++
		} else {
			e.inStreak = false
		}
	}
	if trig {
		e.nTrig++
	}
	e.remain--
	if e.remain > 0 {
		return
	}
	// window complete: statistics and (for the first few events of a call) a log line
	if e.neg {
		minStats.evNegN++
		minStats.evNegDmSum += e.maxDm
		minStats.evNegDmMax = math.Max(minStats.evNegDmMax, e.maxDm)
		minStats.evNegTorSum += e.maxTor
		minStats.evNegTorMax = math.Max(minStats.evNegTorMax, e.maxTor)
		if e.streak > minStats.evNegStreakMax {
			minStats.evNegStreakMax = e.streak
		}
	} else {
		minStats.evBigN++
		minStats.evBigDmSum += e.maxDm
		minStats.evBigDmMax = math.Max(minStats.evBigDmMax, e.maxDm)
		minStats.evBigTorSum += e.maxTor
		minStats.evBigTorMax = math.Max(minStats.evBigTorMax, e.maxTor)
	}
	if e.maxDm > 0.5 {
		minStats.evBad++
	}
	if mini.evLines < MinimizeTraceEvents {
		kind := "huge positive h"
		if e.neg {
			kind = "non-positive h"
		}
		util.Log(fmt.Sprintf("event (%s) at step %d: h_raw=%.3g typical=%.3g | torque after trigger %.3g | next step maxDm=%.3g, window maxDm=%.3g, window max torque=%.3g, window energy-proxy rise=%.3g, non-positive run=%d, further triggers=%d",
			kind, e.step, float64(e.hRaw), float64(e.typ), e.tor0, e.firstDm, e.maxDm, e.maxTor, e.eRise, e.streak, e.nTrig))
		mini.evLines++
	}
	mini.evOpen = false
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

	// diagnostic: the direction must be a descent direction (<k, dir> > 0)
	if MinimizeVerbose {
		if gd := cuda.Dot(k, dir); !(gd > 0) {
			mini.nNoDesc++
		}
		if mini.weighted { // energy metric: dE = -sum_i Ms_i k_i.dir_i, so this is the true descent condition
			wd := cuda.Buffer(3, size)
			cuda.PrecondMsMul(wd, k, mini.ms)
			if gd := cuda.Dot(wd, dir); !(gd > 0) {
				mini.nNoDescW++
			}
			cuda.Recycle(wd)
		}
	}

	// negative curvature on the previous step (MinimizerBBNegMax): go to the trust-region boundary
	if mini.negMax {
		if dmax := cuda.MaxVecNorm(dir); dmax > 0 {
			h = float32(MinimizeMaxStep / dmax)
		}
		mini.negMax = false
	}

	// optional trust region: limit the rotation per step (|h|*|dir| is about the rotation angle in radians).
	// The sign of h is kept, so negative BB steps (escape from a saddle) still work, but their size is bounded.
	if MinimizeMaxStep > 0 {
		if dmax := cuda.MaxVecNorm(dir); dmax > 0 && math.Abs(float64(h))*dmax > MinimizeMaxStep {
			h = float32(math.Copysign(MinimizeMaxStep/dmax, float64(h)))
			mini.nCap++
		}
	}

	// make descent
	cuda.Minimize(m, m0, dir, h)

	// calculate new torque for next step
	k0 := cuda.Buffer(3, size)
	defer cuda.Recycle(k0)
	data.Copy(k0, k)
	torqueFn(k)
	setMaxTorque(k) // report to user

	// just to make the following readable. k0 keeps the old torque (needed by MinimizerBB1Torque).
	dm := m0
	dk := cuda.Buffer(3, size)
	defer cuda.Recycle(dk)

	// calculate step difference of m and k
	cuda.Madd2(dm, m, m0, 1., -1.)
	cuda.Madd2(dk, k, k0, -1., 1.) // reversed due to LLNoPrecess sign

	// get maxdiff and add to list
	max_dm := cuda.MaxVecNorm(dm)
	mini.lastDm.Add(max_dm)
	setLastErr(mini.lastDm.Max()) // report maxDm to user as LastErr

	// diagnostics: energy change by the trapezoid rule, dE ~ -1/2 (k_old + k_new).s, and big steps
	if max_dm > 0.1 {
		mini.nDm01++
	}
	if max_dm > 0.5 {
		mini.nDm05++
	}
	if max_dm > 1.0 {
		mini.nDm10++
	}
	if MinimizeTraceEvery > 0 || MinimizeTraceEvents > 0 {
		mini.eProxy -= 0.5 * float64(cuda.Dot(k0, dm)+cuda.Dot(k, dm))
		if MinimizeTraceEvery > 0 && mini.nStep%MinimizeTraceEvery == 0 {
			util.Log(fmt.Sprintf("trace every: step %d h_used=%g maxDm=%g maxTorque=%g E-proxy=%g", mini.nStep, h, max_dm, cuda.MaxVecNorm(k), mini.eProxy))
		}
	}
	if MinimizeTraceBig > 0 && max_dm > MinimizeTraceBig {
		util.Log(fmt.Sprintf("trace big step %d: h_used=%g maxDm=%g E-proxy=%g", mini.nStep, h, max_dm, mini.eProxy))
	}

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

	bb1 := NSteps%2 == 0 && !MinimizeBB2Only // BB1 (numerator s.P^-1 s) on this step, otherwise BB2 (numerator s.y)
	var nom, div float32
	if MinimizeBBAdaptive && !MinimizeBB2Only {
		// BB1 = ss/sy, BB2 = sy/yy, BB2/BB1 = cos^2(s,y) (in the P metric). When s.y is small or negative BB1 is
		// meaningless (unbounded) and BB2, which is bounded by |s|/|y|, is used. Negative steps remain possible,
		// but only as bounded BB2 steps.
		var ss, yy float32
		sy := dot(dm, dk)
		if mini.pc == nil {
			ss = dot(dm, dm)
			yy = dot(dk, dk)
		} else {
			tmp := cuda.Buffer(3, size)
			defer cuda.Recycle(tmp)
			if MinimizeBB1Torque {
				ss = h * dot(dm, k0) // P^-1 s ~ h*k_old
			} else {
				mini.pc.applyInv(tmp, dm, m) // P^-1 s
				ss = dot(dm, tmp)
			}
			mini.pc.apply(tmp, dk, m, mini.pc.ncf == 3 && MinimizeBB2ProjectY) // P y
			yy = dot(dk, tmp)
		}
		bb1 = sy > 0 && ss > 0 && yy > 0 && float64(sy)*float64(sy) >= MinimizeBBKappa*float64(ss)*float64(yy)
		if bb1 {
			nom, div = ss, sy
		} else {
			nom, div = sy, yy
		}
	} else if mini.pc == nil {
		if bb1 {
			nom = dot(dm, dm)
			div = dot(dm, dk)
		} else {
			nom = dot(dm, dk)
			div = dot(dk, dk)
		}
	} else {
		tmp := cuda.Buffer(3, size)
		defer cuda.Recycle(tmp)
		if bb1 {
			wantX := MinimizeBB1Exact > 0 || MinimizeBB1Compare
			var nomT, nomAM, nomX float32
			if MinimizeBB1Torque || wantX {
				nomT = h * dot(dm, k0) // P^-1 s ~ h*k_old (h is the step actually used, possibly capped)
			}
			if !MinimizeBB1Torque || wantX {
				mini.pc.applyInv(tmp, dm, m) // (K_A+K_B)/2 s: exact P^-1 s for one tiling, only an upper bound for two
				nomAM = dot(dm, tmp)
			}
			if wantX {
				// exact: s_T.(Pi P Pi)^-1 s_T on the tangent space at m_old (where the direction was formed)
				mOld := cuda.Buffer(3, size)
				defer cuda.Recycle(mOld)
				cuda.Madd2(mOld, m, dm, 1, -1) // m_old = m_new - s
				sT := cuda.Buffer(3, size)
				defer cuda.Recycle(sT)
				data.Copy(sT, dm)
				cuda.PrecondTangent(sT, mOld)
				wx := cuda.Buffer(3, size)
				defer cuda.Recycle(wx)
				iters := MinimizeBB1Exact
				if iters < 1 {
					iters = 8 // reference quality for MinimizerBB1Compare
				}
				rel := mini.pc.applyInvExact(wx, sT, mOld, iters)
				nomX = dot(sT, wx)
				if nomX > 0 {
					rAM := float64(nomAM) / float64(nomX)
					rT := float64(nomT) / float64(nomX)
					mini.cmpN++
					mini.cmpAMsum += rAM
					mini.cmpTsum += rT
					mini.cmpAMmax = math.Max(mini.cmpAMmax, rAM)
					mini.cmpTmax = math.Max(mini.cmpTmax, rT)
					if rAM > 1.5 || rAM < 1/1.5 {
						mini.cmpAM15++
					}
					if rT > 1.5 || rT < 1/1.5 {
						mini.cmpT15++
					}
					mini.cmpRel = math.Max(mini.cmpRel, rel)
				}
			}
			switch {
			case MinimizeBB1Exact > 0:
				nom = nomX
			case MinimizeBB1Torque:
				nom = nomT
			default:
				nom = nomAM
			}
			div = dot(dm, dk)
		} else {
			// optional (tensor mode only): project y like the direction. Off by default: the scalar path does not,
			// and with it on a scalar-equivalent (kd = 0) tensor run took ~10x more steps in one test.
			mini.pc.apply(tmp, dk, m, mini.pc.ncf == 3 && MinimizeBB2ProjectY) // P y
			nom = dot(dm, dk)
			div = dot(dk, tmp)
		}
	}
	var diagSy, diagYy float32
	if MinimizeTraceStability {
		diagSy = dot(dm, dk)
		if mini.pc == nil {
			diagYy = dot(dk, dk)
		} else {
			t2 := cuda.Buffer(3, size)
			defer cuda.Recycle(t2)
			mini.pc.apply(t2, dk, m, false)
			diagYy = dot(dk, t2)
		}
	}
	if bb1 && MinimizeBB1Scale != 1 {
		nom *= float32(MinimizeBB1Scale)
	}
	hPrev := h
	if bb1 {
		if nom <= 0 {
			mini.nNegNom++ // s.P^-1 s (or h*s.k_old) should be > 0
		}
		if div <= 0 {
			mini.nNegCurv++ // div = s.y
		}
	} else if nom <= 0 {
		mini.nNegCurv++ // nom = s.y
	}
	if div != 0. {
		mini.h = nom / div
	} else { // in case of division by zero
		mini.h = 1e-4
	}
	hRaw := mini.h // the raw BB estimate, before any safeguard changes it
	if MinimizeTraceFirst > 0 && mini.nStep < MinimizeTraceFirst {
		util.Log(stepRec{mini.nStep, h, nom, div, mini.h, max_dm}.String())
	}
	if MinimizeTrace > 0 {
		rec := stepRec{mini.nStep, h, nom, div, mini.h, max_dm}
		if mini.onset {
			if mini.traceAfter > 0 {
				util.Log(rec.String())
				mini.traceAfter--
			}
		} else {
			mini.ring = append(mini.ring, rec)
			if len(mini.ring) > MinimizeTrace {
				mini.ring = mini.ring[1:]
			}
			if mini.h <= 0 || mini.h != mini.h || math.IsInf(float64(mini.h), 0) {
				mini.onset = true
				mini.traceAfter = MinimizeTrace
				util.Log(fmt.Sprintf("trace: first non-positive step size at step %d of this call; the preceding steps and the next %d follow", mini.nStep, MinimizeTrace))
				for _, r := range mini.ring {
					util.Log(r.String())
				}
			}
		}
	}
	mini.nStep++
	if mini.h <= 0 || mini.h != mini.h || math.IsInf(float64(mini.h), 0) {
		mini.nNeg++ // negative curvature along the step (or a breakdown of the formula)
		if MinimizeBBSafeguard {
			mini.h = hPrev
		} else if MinimizeBBNegMax && MinimizeMaxStep > 0 {
			mini.negMax = true // the step size itself is set at the start of the next Step()
			mini.h = hPrev
		} else if MinimizeBBNegAbs && mini.h < 0 {
			mini.h = -mini.h // negative curvature: step downhill instead (bounded by MinimizerMaxStep)
		}
	} else if mini.h > mini.hMax {
		mini.hMax = mini.h
	}

	mini.guardNegative(hPrev)
	mini.trackEvents(hRaw, max_dm, k)
	mini.noteStep(hRaw)
	if MinimizeTraceStability {
		mini.noteStability(max_dm, diagSy, diagYy)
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
		if len(mini.pc.til) > 1 && !MinimizeBB1Torque && !MinimizeBB2Only {
			//util.Log("minimize: WARNING: overlapping tilings with MinimizerBB1Torque=false use an approximate P^-1 in BB1; this stalled in tests. Set MinimizerBB1Torque=true")
		}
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
	minStats.calls++
	minStats.steps += NSteps - n0
	if !MinimizeConverged {
		minStats.unconverged++
	}
	if mini.nNeg > 0 {
		minStats.callsNegH++
	}
	minStats.negH += mini.nNeg
	minStats.negNom += mini.nNegNom
	minStats.negCurv += mini.nNegCurv
	minStats.noDesc += mini.nNoDesc
	minStats.noDescW += mini.nNoDescW
	minStats.capped += mini.nCap
	for c := 0; c < 2; c++ {
		minStats.stabN[c] += mini.stabN[c]
		minStats.stabBig[c] += mini.stabBig[c]
	}
	minStats.stabR4 += mini.stabR4
	minStats.stabR10 += mini.stabR10
	minStats.nDm01 += mini.nDm01
	minStats.nDm05 += mini.nDm05
	minStats.nDm10 += mini.nDm10
	if mini.maxStreak > minStats.maxStreak {
		minStats.maxStreak = mini.maxStreak
	}
	minStats.negUsed += mini.nNegUsed
	minStats.guardBig += mini.nGuardBig
	minStats.guardMany += mini.nGuardMany
	minStats.cmpN += mini.cmpN
	minStats.cmpAM15 += mini.cmpAM15
	minStats.cmpT15 += mini.cmpT15
	minStats.cmpAMsum += mini.cmpAMsum
	minStats.cmpTsum += mini.cmpTsum
	minStats.cmpAMmax = math.Max(minStats.cmpAMmax, mini.cmpAMmax)
	minStats.cmpTmax = math.Max(minStats.cmpTmax, mini.cmpTmax)
	minStats.cmpRel = math.Max(minStats.cmpRel, mini.cmpRel)
	if mini.hMax > minStats.hMax {
		minStats.hMax = mini.hMax
	}
	if MinimizeVerbose {
		blk := -1
		if mini.pc != nil {
			blk = mini.pc.block
		}
		util.Log(fmt.Sprintf("minimize[v14]: precond=%v block=%d weightedBB=%v steps=%d converged=%v final h=%g negH=%d negNom=%d negCurv=%d noDescent=%d noDescentW=%d maxH=%g capped=%d lastDm=%g",
			mini.pc != nil, blk, mini.weighted, NSteps-n0, MinimizeConverged, mini.h, mini.nNeg, mini.nNegNom, mini.nNegCurv, mini.nNoDesc, mini.nNoDescW, mini.hMax, mini.nCap, mini.lastDm.Max()))
	}
	stepper.Free()
	return MinimizeConverged
}
