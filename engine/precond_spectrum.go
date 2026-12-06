package engine

// Spectrum diagnostic for the Minimize preconditioner.
//
// Estimates the extreme eigenvalues (and the distribution) of the operator that steepest descent actually
// iterates on, A = P H on the tangent space of m, where
//
//   - H is the true Hessian-vector product of the energy (full effective field: exchange, demag, anisotropy,
//     Zeeman, ...), obtained by a central finite difference of the torque, including the projection
//     perpendicular to m (the Riemannian Hessian), and
//   - P is the preconditioner exactly as Minimize would build it from the current settings
//     (MinimizerPrecondBlock, MinimizerPrecondOverlap, MinimizerPrecondTensor, ...); P = 1 for the
//     NoPrecond variant.
//
// The step is m <- m + h P k, so the iteration matrix is I - h P H.
//
// IMPORTANT: P H is NOT self-adjoint in the Ms-weighted Euclidean inner product (a,b) = sum_i Ms_i a_i.b_i,
// because P and H do not commute. It is self-adjoint in (a,b)_B = (a, P^-1 b). Lanczos therefore runs in that
// inner product, written (like PCG) so that only applications of H and P are needed, never P^-1:
//
//     q_j = P u_j,   alpha_j = (q_j, H q_j),   r = H q_j - alpha_j u_j - beta_j u_{j-1},
//     beta_{j+1}^2 = (P r, r),   u_{j+1} = r / beta_{j+1},   q_{j+1} = P r / beta_{j+1}
//
// (q_j are the B-orthonormal Lanczos vectors, u_j = P^-1 q_j). The eigenvalues of the tridiagonal matrix
// (alpha, beta) are the Ritz values of P H; the extreme ones converge first. Optionally all vectors are
// stored and reorthogonalized (see below). With P = 1 this reduces to ordinary Lanczos.
//
// All Lanczos vectors are kept tangent to m (projected every iteration): a normal component is an
// eigenvector of P H with eigenvalue 0 and would otherwise grow exponentially in the recurrence.
//
// Valid at any state, converged or not. Away from a minimum H can have negative eigenvalues (negative
// curvature); then lambda_min < 0 is itself the information and lambda_max/lambda_min is not a condition
// number. The number of negative eigenvalues of P H equals that of H for any SPD P, so a Ritz value
// that is negative with P but positive without P signals a problem (non-SPD P, or noise).
//
// Usage in an .mx3 script:
//
//     MinimizerPrecondBlock = 8
//     MinimizerPrecondOverlap = true
//     print(MinimizerSpectrum(100))          // current preconditioner settings
//     print(MinimizerSpectrumNoPrecond(100)) // P = 1, for reference
//
// Both return lambda_max/lambda_min. The eigenvalues are in Tesla (H maps m to a field; P is dimensionless),
// so compare condition numbers and the shape of the distribution between settings, not absolute values.
//
// Without reorthogonalization the recurrence can break down in float32 once the extreme Ritz values have
// converged (Ritz values then leave the spectrum). MinimizerSpectrumReorth (default true) stores all Lanczos
// vectors and reorthogonalizes in the B inner product (no extra P applications: P r is updated from the
// stored q_i). Memory: 2*iters vectors of 3 floats per cell; it is switched off above 2 GB. A plateau of the
// extreme Ritz values followed by a jump is reported.
//
// Cost: per Lanczos iteration 2 torque evaluations and 1 preconditioner application.

import (
	"bufio"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// rotation (radians, roughly) of the largest cell in the finite-difference probe of the Hessian
var SpectrumEps = 1e-3

// full reorthogonalization of the Lanczos vectors (needs memory for 2*iters vectors)
var SpectrumReorth = true

// seed of the random Lanczos start vector (a different seed can reveal eigenvalues that the start vector hardly excites)
var SpectrumSeed = 12345

func init() {
	DeclVar("MinimizerSpectrumEps", &SpectrumEps, "MinimizerSpectrum: finite-difference probe size, the largest rotation (radians) of a cell when applying the Hessian (default 1e-3)")
	DeclVar("MinimizerSpectrumSeed", &SpectrumSeed, "MinimizerSpectrum: seed of the random start vector (default 12345)")
	DeclVar("MinimizerSpectrumReorth", &SpectrumReorth, "MinimizerSpectrum: reorthogonalize the Lanczos vectors against all previous ones (default true; needs memory for 2*iterations vectors, switched off automatically above 2 GB)")
	DeclFunc("MinimizerSpectrum", PrecondSpectrum, "Lanczos estimate (given number of iterations) of the spectrum of P*H for the current preconditioner settings; logs lambda_min, lambda_max and Ritz-value quantiles, returns lambda_max/lambda_min. P is built as Minimize() would, whether or not MinimizerPrecond is set")
	DeclFunc("MinimizerSpectrumNoPrecond", PrecondSpectrumNone, "Same as MinimizerSpectrum but with P = 1 (plain steepest descent), for reference")
	DeclFunc("MinimizerSpectrumSoftMode", PrecondSpectrumSoftMode, "Like MinimizerSpectrum(iters), and writes the eigenvector of the smallest eigenvalue of P*H (the slowest-converging mode, a rotation field of the magnetization) to a text file with columns ix iy iz mx my mz vx vy vz; logs how localized it is")
	DeclFunc("MinimizerSpectrumSoftModeNoPrecond", PrecondSpectrumSoftModeNone, "Like MinimizerSpectrumSoftMode but with P = 1: the soft mode of the Hessian itself")
}

// Eigenvalues (ascending) of the symmetric tridiagonal matrix with diagonal diag and off-diagonal off
// (len(off) >= len(diag)-1; off[i] couples i and i+1). Implicit QL, eigenvalues only.
func tridiagEigenvalues(diag, off []float64) []float64 {
	n := len(diag)
	d := append([]float64(nil), diag...)
	e := make([]float64, n)
	copy(e, off[:n-1])
	for l := 0; l < n; l++ {
		iter := 0
		for {
			m := l
			for ; m < n-1; m++ {
				dd := math.Abs(d[m]) + math.Abs(d[m+1])
				if math.Abs(e[m]) <= 1e-15*dd {
					break
				}
			}
			if m == l {
				break
			}
			iter++
			if iter > 100 {
				break
			}
			g := (d[l+1] - d[l]) / (2 * e[l])
			r := math.Hypot(g, 1)
			g = d[m] - d[l] + e[l]/(g+math.Copysign(r, g))
			s, c, p := 1.0, 1.0, 0.0
			i := m - 1
			for ; i >= l; i-- {
				f := s * e[i]
				b := c * e[i]
				r = math.Hypot(f, g)
				e[i+1] = r
				if r == 0 {
					d[i+1] -= p
					e[m] = 0
					break
				}
				s = f / r
				c = g / r
				g = d[i+1] - p
				r = (d[i]-g)*s + 2*c*b
				p = s * r
				d[i+1] = g + p
				g = c*r - b
			}
			if r == 0 && i >= l {
				continue
			}
			d[l] -= p
			e[l] = g
			e[m] = 0
		}
	}
	sort.Float64s(d)
	return d
}

// Preconditioned Lanczos on A = P H (see the header). pc == nil means P = 1.
func spectrumRun(label string, pc *precond, iters int, softFile string) float64 {
	if iters < 2 {
		iters = 2
	}
	m := M.Buffer()
	size := m.Size()

	// same conditions as inside Minimize(): no precession, no thermal noise
	prevPrecess, prevRelaxing := Precess, relaxing
	Precess = false
	relaxing = true
	defer func() { Precess, relaxing = prevPrecess, prevRelaxing }()

	var bufs []*data.Slice
	get := func() *data.Slice {
		b := cuda.Buffer(3, size)
		bufs = append(bufs, b)
		return b
	}
	defer func() {
		for _, b := range bufs {
			cuda.Recycle(b)
		}
	}()

	m0 := get()
	data.Copy(m0, m)
	defer data.Copy(m, m0) // restore the magnetization (runs before the buffers are recycled)

	u, uPrev, q, qn, w, kp, km, wbuf := get(), get(), get(), get(), get(), get(), get(), get()

	ms := Msat.MSlice()
	defer ms.Recycle()
	// (a,b) = sum_i Ms_i a_i.b_i
	dotM := func(a, b *data.Slice) float64 {
		cuda.PrecondMsMul(wbuf, a, ms)
		return float64(cuda.Dot(wbuf, b))
	}

	// out = Pi H v, with H v = (k(m0 - e v) - k(m0 + e v)) / (2e)  (k = torque, y = k_old - k_new = H s)
	applyH := func(out, v *data.Slice) {
		vmax := cuda.MaxVecNorm(v)
		if !(vmax > 0) {
			cuda.Madd2(out, v, v, 0, 0)
			return
		}
		e := float32(SpectrumEps / vmax)
		cuda.Madd2(m, m0, v, 1, e)
		M.normalize()
		torqueFn(kp)
		cuda.Madd2(m, m0, v, 1, -e)
		M.normalize()
		torqueFn(km)
		data.Copy(m, m0)
		cuda.Madd2(out, km, kp, 1/(2*e), -1/(2*e))
		cuda.PrecondTangent(out, m0)
	}

	// dst = Pi P src (src tangent); dst and src must differ
	applyP := func(dst, src *data.Slice) {
		if pc == nil {
			data.Copy(dst, src)
		} else {
			pc.apply(dst, src, m0, true)
		}
		cuda.PrecondTangent(dst, m0) // also for point Jacobi, whose apply does not project
	}

	// random tangent start vector u_0, zero in empty cells; q_0 = P u_0, normalized so that (q_0, u_0) = 1
	{
		rng := rand.New(rand.NewSource(int64(SpectrumSeed))) // fixed seed: runs with different settings are comparable
		h := m0.HostCopy()
		hh := h.Host()
		for i := range hh[0] {
			if hh[0][i] == 0 && hh[1][i] == 0 && hh[2][i] == 0 {
				continue
			}
			hh[0][i] = float32(rng.Float64()*2 - 1)
			hh[1][i] = float32(rng.Float64()*2 - 1)
			hh[2][i] = float32(rng.Float64()*2 - 1)
		}
		data.Copy(u, h)
		cuda.PrecondTangent(u, m0)
		applyP(q, u)
		n2 := dotM(q, u)
		if !(n2 > 0) {
			util.Log(fmt.Sprintf("MinimizerSpectrum [%s]: (P u, u) = %g is not positive for the start vector (empty magnetization, or P is not positive definite)", label, n2))
			return -1
		}
		s := float32(1 / math.Sqrt(n2))
		cuda.Madd2(w, u, u, s, 0)
		u, w = w, u
		cuda.Madd2(qn, q, q, s, 0)
		q, qn = qn, q
	}

	// optional full reorthogonalization: keep all u_j and q_j
	reorth := SpectrumReorth || softFile != "" // the soft mode is assembled from the stored Lanczos vectors
	if reorth {
		nCells := float64(size[0]) * float64(size[1]) * float64(size[2])
		if 2*float64(iters)*12*nCells > 2e9 {
			util.Log("MinimizerSpectrum: too many cells for storing all Lanczos vectors (> 2 GB), running without reorthogonalization")
			reorth = false
		}
	}
	// The stored vectors are allocated outside the cuda.Buffer pool (which is meant for short-lived scratch
	// space and panics when too many buffers are outstanding) and freed on return.
	var us, qs []*data.Slice
	defer func() {
		for _, s := range us {
			s.Free()
		}
		for _, s := range qs {
			s.Free()
		}
	}()
	store := func() {
		if !reorth {
			return
		}
		a, b := cuda.NewSlice(3, size), cuda.NewSlice(3, size)
		data.Copy(a, u)
		data.Copy(b, q)
		us = append(us, a)
		qs = append(qs, b)
	}
	store()

	var alpha, beta []float64
	var cpLo, cpHi []float64 // extreme Ritz values at the checkpoints
	betaPrev := 0.0

	ritz := func() []float64 {
		n := len(alpha)
		return tridiagEigenvalues(alpha[:n], beta[:n])
	}
	quant := func(ev []float64, p float64) float64 { return ev[int(p*float64(len(ev)-1)+0.5)] }

	for j := 0; j < iters; j++ {
		applyH(w, q)
		a := dotM(q, w)
		cuda.Madd2(w, w, u, 1, float32(-a)) // w = r = H q_j - alpha u_j - beta_j u_{j-1}
		if j > 0 {
			cuda.Madd2(w, w, uPrev, 1, float32(-betaPrev))
		}
		// Keep the Lanczos vectors exactly tangent. A component along m is an eigenvector of P H with
		// eigenvalue 0 (outside the spectrum); the recurrence amplifies it exponentially (rate set by how
		// close 0 is to [lambda_min, lambda_max]), so a rounding-level seed would eventually spoil the
		// B inner product ((P r, r) < 0) and the Ritz values.
		cuda.PrecondTangent(w, m0)
		applyP(qn, w)
		if reorth {
			// make r B-orthogonal to all previous q_i: r -= (q_i, r) u_i, and P r -= (q_i, r) q_i
			for i := range us {
				c := dotM(qs[i], w)
				cuda.Madd2(w, w, us[i], 1, float32(-c))
				cuda.Madd2(qn, qn, qs[i], 1, float32(-c))
			}
		}
		b2 := dotM(qn, w) // beta_{j+1}^2 = (P r, r)
		alpha = append(alpha, a)
		if !(b2 > 0) {
			beta = append(beta, 0)
			if b2 < 0 {
				util.Log(fmt.Sprintf("spectrum [%s]: (P r, r) = %g < 0 at iteration %d: P is not positive definite (or the result is noise-dominated); stopping", label, b2, j+1))
			}
			break
		}
		b := math.Sqrt(b2)
		beta = append(beta, b)

		if (j+1)%10 == 0 && j+1 < iters && len(alpha) > 1 {
			ev := ritz()
			lo, hi := ev[0], ev[len(ev)-1]
			cpLo = append(cpLo, lo)
			cpHi = append(cpHi, hi)
			util.Log(fmt.Sprintf("spectrum [%s]: after %d iterations: lambda_min=%.5g lambda_max=%.5g", label, j+1, lo, hi))
		}
		if b < 1e-7*math.Abs(a) {
			break // invariant subspace found
		}
		cuda.Madd2(uPrev, w, w, float32(1/b), 0) // u_{j+1} = r/beta goes into the buffer of u_{j-1}
		u, uPrev = uPrev, u
		cuda.Madd2(q, qn, qn, float32(1/b), 0) // q_{j+1} = P r/beta overwrites q_j (no longer needed)
		store()
		betaPrev = b
	}

	if len(alpha) < 2 {
		util.Log(fmt.Sprintf("spectrum [%s]: Lanczos broke down after %d iteration(s), alpha=%v", label, len(alpha), alpha))
		return -1
	}
	ev := ritz()
	lmin, lmax := ev[0], ev[len(ev)-1]
	cond := lmax / lmin
	util.Log(fmt.Sprintf("spectrum [%s]: %d Lanczos iterations: lambda_min=%.5g lambda_max=%.5g cond=%.5g | Ritz quantiles 10%%=%.4g 25%%=%.4g 50%%=%.4g 75%%=%.4g 90%%=%.4g",
		label, len(alpha), lmin, lmax, cond, quant(ev, 0.1), quant(ev, 0.25), quant(ev, 0.5), quant(ev, 0.75), quant(ev, 0.9)))
	// plateau followed by a jump: breakdown of the recurrence (or a late-converging eigenvalue)
	rel := func(a, b float64) float64 { return math.Abs(a-b) / math.Max(math.Max(math.Abs(a), math.Abs(b)), 1e-30) }
	usedPlateau := false
	for i := 0; i+1 < len(cpLo); i++ {
		if rel(cpLo[i], cpLo[i+1]) < 5e-3 && rel(cpHi[i], cpHi[i+1]) < 5e-3 {
			pl, ph := cpLo[i+1], cpHi[i+1]
			if rel(pl, lmin) > 0.05 || rel(ph, lmax) > 0.05 {
				why := "numerical breakdown of the Lanczos recurrence is possible (no reorthogonalization); the plateau values are returned"
				if reorth {
					why = "with reorthogonalization this is most likely a late-converging eigenvalue, so the final values are the ones to use (try a larger iteration count or another MinimizerSpectrumSeed to check)"
				}
				util.Log(fmt.Sprintf("spectrum [%s]: NOTE the extreme Ritz values were stable at lambda_min=%.5g lambda_max=%.5g (cond=%.5g, iteration %d) and changed afterwards: %s", label, pl, ph, ph/pl, 10*(i+2), why))
				if !reorth && pl > 0 {
					cond = ph / pl // trust the plateau
					usedPlateau = true
				}
			}
			break
		}
	}
	if lmin <= 0 && !usedPlateau {
		util.Log(fmt.Sprintf("spectrum [%s]: WARNING lambda_min <= 0: negative curvature (not at a stable minimum), a zero mode (e.g. global rotation), or noise; the condition number is not meaningful", label))
	}
	if softFile != "" {
		n := len(alpha)
		if !reorth || len(qs) < n {
			util.Log("MinimizerSpectrum: the soft mode needs the stored Lanczos vectors (too many cells, > 2 GB); not written")
		} else {
			// eigenvector y of the tridiagonal matrix for lambda_min; the Ritz vector is sum_j y_j q_j
			y := tridiagEigenvector(alpha[:n], beta[:n-1], lmin)
			x := get()
			cuda.Madd2(x, qs[0], qs[0], float32(y[0]), 0)
			for j := 1; j < n; j++ {
				cuda.Madd2(x, x, qs[j], 1, float32(y[j]))
			}
			writeSpectrumVector(softFile, label, lmin, m0, x)
		}
	}
	return cond
}

// Eigenvector (unit 2-norm) of the symmetric tridiagonal matrix (diag, off) for the eigenvalue theta,
// by inverse iteration (Thomas algorithm, without pivoting, with a tiny shift off the eigenvalue).
func tridiagEigenvector(diag, off []float64, theta float64) []float64 {
	n := len(diag)
	const tiny = 1e-30
	sigma := theta - 1e-9*math.Max(math.Abs(theta), 1e-12)
	y := make([]float64, n)
	for i := range y {
		y[i] = 1
	}
	cp := make([]float64, n)
	dp := make([]float64, n)
	for it := 0; it < 4; it++ {
		piv := diag[0] - sigma
		if math.Abs(piv) < tiny {
			piv = tiny
		}
		if n > 1 {
			cp[0] = off[0] / piv
		}
		dp[0] = y[0] / piv
		for i := 1; i < n; i++ {
			piv = diag[i] - sigma - off[i-1]*cp[i-1]
			if math.Abs(piv) < tiny {
				piv = tiny
			}
			if i < n-1 {
				cp[i] = off[i] / piv
			}
			dp[i] = (y[i] - off[i-1]*dp[i-1]) / piv
		}
		y[n-1] = dp[n-1]
		for i := n - 2; i >= 0; i-- {
			y[i] = dp[i] - cp[i]*y[i+1]
		}
		nrm := 0.0
		for _, v := range y {
			nrm += v * v
		}
		nrm = math.Sqrt(nrm)
		if !(nrm > 0) || math.IsInf(nrm, 0) {
			break
		}
		for i := range y {
			y[i] /= nrm
		}
	}
	return y
}

// Writes the vector field x (scaled to a maximum norm of 1) next to the magnetization m0 as text
// (columns: ix iy iz mx my mz vx vy vz) and logs how localized it is.
func writeSpectrumVector(fname, label string, lambda float64, m0, x *data.Slice) {
	size := m0.Size()
	nx, ny, nz := size[0], size[1], size[2]
	N := nx * ny * nz
	hm := m0.HostCopy().Host()
	hx := x.HostCopy().Host()

	norm := func(i int) float64 {
		return math.Sqrt(float64(hx[0][i])*float64(hx[0][i]) + float64(hx[1][i])*float64(hx[1][i]) + float64(hx[2][i])*float64(hx[2][i]))
	}
	vmax := 0.0
	for i := 0; i < N; i++ {
		vmax = math.Max(vmax, norm(i))
	}
	if !(vmax > 0) {
		util.Log("MinimizerSpectrum: the soft mode is zero; not written")
		return
	}
	scale := 1 / vmax

	// localization: participation fraction (1 = uniform weight, 1/N = a single cell), centroid, spread
	var s2, s4, cx, cy, cz, left float64
	nAct, imax, wmax := 0, 0, 0.0
	for i := 0; i < N; i++ {
		if hm[0][i] == 0 && hm[1][i] == 0 && hm[2][i] == 0 {
			continue
		}
		nAct++
		v := norm(i) * scale
		w := v * v
		ix, iy, iz := i%nx, (i/nx)%ny, i/(nx*ny)
		s2 += w
		s4 += w * w
		cx += w * float64(ix)
		cy += w * float64(iy)
		cz += w * float64(iz)
		if ix < nx/2 {
			left += w
		}
		if w > wmax {
			wmax, imax = w, i
		}
	}
	cx, cy, cz = cx/s2, cy/s2, cz/s2
	var spread2 float64
	for i := 0; i < N; i++ {
		if hm[0][i] == 0 && hm[1][i] == 0 && hm[2][i] == 0 {
			continue
		}
		v := norm(i) * scale
		ix, iy, iz := i%nx, (i/nx)%ny, i/(nx*ny)
		dx, dy, dz := float64(ix)-cx, float64(iy)-cy, float64(iz)-cz
		spread2 += v * v * (dx*dx + dy*dy + dz*dz)
	}
	pf := s2 * s2 / (float64(nAct) * s4)

	f, err := os.Create(fname)
	if err != nil {
		util.Log(fmt.Sprintf("MinimizerSpectrum: cannot write %s: %v", fname, err))
		return
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	defer w.Flush()
	fmt.Fprintf(w, "# soft mode of P*H [%s], eigenvalue %.6g; grid %d x %d x %d; v scaled to max norm 1\n", label, lambda, nx, ny, nz)
	fmt.Fprintf(w, "# ix iy iz mx my mz vx vy vz\n")
	for i := 0; i < N; i++ {
		fmt.Fprintf(w, "%d %d %d %.6g %.6g %.6g %.6g %.6g %.6g\n", i%nx, (i/nx)%ny, i/(nx*ny),
			hm[0][i], hm[1][i], hm[2][i], float64(hx[0][i])*scale, float64(hx[1][i])*scale, float64(hx[2][i])*scale)
	}
	abs, _ := filepath.Abs(fname)
	util.Log(fmt.Sprintf("soft mode [%s] (eigenvalue %.5g): participation fraction %.3g (1 = uniform, %.3g = one cell) | max at cell (%d,%d,%d) | weighted centroid (%.1f,%.1f,%.1f), rms spread %.1f cells | weight in ix < nx/2: %.1f%% | written to %s",
		label, lambda, pf, 1/float64(nAct), imax%nx, (imax/nx)%ny, imax/(nx*ny), cx, cy, cz, math.Sqrt(spread2/s2), 100*left/s2, abs))
}

// Spectrum of P*H for the preconditioner as Minimize() would build it from the current settings.
func precondSpectrum(iters int, softFile string) float64 {
	pc := buildPrecond(M.Buffer().Size())
	defer releasePrecond(pc)
	label := "point Jacobi"
	if pc.block > 0 {
		label = fmt.Sprintf("block=%d tilings=%d ncf=%d schwarz=%d", pc.block, len(pc.til), pc.ncf, pc.mode)
	}
	if pc.block > 0 && len(pc.til) == 2 && pc.mode == schwarzAlternate {
		// The alternating variant uses a different P on every step, so there is no single spectrum: report
		// each tiling on its own (the result is for tiling 0). Whether alternating helps has to be judged from
		// the minimize runs (steps, wall time).
		var c0 float64
		for k := range pc.til {
			pc.pin = k + 1
			sf := softFile
			if sf != "" {
				sf = fmt.Sprintf("%s.tiling%d", softFile, k)
			}
			c := spectrumRun(fmt.Sprintf("%s, tiling %d only", label, k), pc, iters, sf)
			if k == 0 {
				c0 = c
			}
		}
		pc.pin = 0
		return c0
	}
	return spectrumRun(label, pc, iters, softFile)
}

func PrecondSpectrum(iters int) float64 { return precondSpectrum(iters, "") }

// Same, and writes the soft mode (eigenvector of the smallest eigenvalue) to a text file.
func PrecondSpectrumSoftMode(iters int, fname string) float64 { return precondSpectrum(iters, fname) }

// Spectrum of H alone (P = 1).
func PrecondSpectrumNone(iters int) float64 {
	return spectrumRun("no preconditioner", nil, iters, "")
}

func PrecondSpectrumSoftModeNone(iters int, fname string) float64 {
	return spectrumRun("no preconditioner", nil, iters, fname)
}
