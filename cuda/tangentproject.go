package cuda

import (
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// TangentProject projects q onto the tangent space of the unit sphere at m, in place, per cell:
//
//	q -= (q . m) m / (m . m)
//
// Cells with m = 0 are unchanged. Because g . m = 0 for the energy gradient g, this leaves g . q unchanged.
func TangentProject(q, m *data.Slice) {
	util.Argument(q.Size() == m.Size())
	util.Argument(q.NComp() == 3 && m.NComp() == 3)
	N := q.Len()
	cfg := make1DConf(N)
	k_tangentproject_async(q.DevPtr(X), q.DevPtr(Y), q.DevPtr(Z),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z), N, cfg)
}
