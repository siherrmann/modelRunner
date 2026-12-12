// Package ops resolves the MathEngine of a core.GPUContext and holds the attention scale helper.
//
// The allocate-and-dispatch wrappers that used to live here (MatMul, LayerNorm, SiLU, Conv1D/2D, ConvTranspose1D, ELU,
// VarianceNorm: one Eager* dispatch per call) are gone: every modality records its forward pass into a compiled program
// (modelrunner/graph/prog over gpuer/backend.Rec) instead of dispatching op by op. The originals are archived in
// _quarantine/t6d-b2-2026-10-31/modelrunner/graph/ops/.
package ops

import (
	"math"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

// MathEngine returns the engine behind the context's weight holder, or nil.
func MathEngine(ctx core.GPUContext) backend.MathEngine {
	if ml, ok := ctx.Weights.(*core.ModelLoader); ok && ml != nil && ml.Base != nil && ml.Base.Gpuer != nil {
		return ml.Base.Gpuer.Engine
	}
	if wm, ok := ctx.Weights.(*core.WeightManager); ok && wm != nil && wm.Base != nil && wm.Base.Gpuer != nil {
		return wm.Base.Gpuer.Engine
	}
	return nil
}

// AttentionScale is 1/sqrt(headDim) (1 for a non-positive head dimension).
func AttentionScale(headDim int) float32 {
	if headDim <= 0 {
		return 1.0
	}
	return float32(1.0 / math.Sqrt(float64(headDim)))
}
