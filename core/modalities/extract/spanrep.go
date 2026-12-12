package extract

import (
	"github.com/siherrmann/gpuer/backend"
)

// gpuSpanRepLayer implements GLiNER's SpanMarkerV0: project start/end word
// representations separately, gather at each candidate span's start/end
// word index, concat+relu, then a final projection MLP -- ported from
// gliner.modeling.span_rep.SpanMarkerV0.forward (real gliner Python
// package, github.com/urchade/GLiNER). Every stage runs on-device; see
// apply's own doc comment.
type gpuSpanRepLayer struct {
	ProjectStart gpuMLP
	ProjectEnd   gpuMLP
	OutProject   gpuMLP // input dim = 2*hidden (start_rep ++ end_rep)
	MaxWidth     int
}

func (s gpuSpanRepLayer) close(drv backend.GPUDriver) {
	s.ProjectStart.close(drv)
	s.ProjectEnd.close(drv)
	s.OutProject.close(drv)
}

// TODO: add comment
