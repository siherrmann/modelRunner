package vlm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/ops"
)

// The generic GPU dispatch helpers live in graph/ops, shared with
// modalities/diffusion and modalities/audio. This package's copies had drifted:
// the engine lookup did not handle *core.WeightManager (so those contexts
// silently produced zero-filled buffers), the matmul still used the MPS path
// diffusion had already routed around, and Conv2D was missing the nil-weight
// guard. All three are fixed by delegating.

// engineResolver is a core.WeightResolver that carries nothing but a
// MathEngine. The SmolVLM vision tower and projector build their own
// core.GPUContext (Driver/Stream/BufferPool, no ModelLoader/WeightManager),
// and graph/ops.MathEngine can only find an engine through one of those two
// holder types -- so every ops.* helper on such a context silently
// dispatched nothing (Eager* returns nil for a nil engine) and returned an
// uninitialised/zero buffer. That made the patch-embedding conv, all QKV/out/
// MLP matmuls, both layer norms and the attention of the SigLIP tower, plus
// the projector matmul, no-ops: the image never influenced the LLM.
type engineResolver struct{ eng backend.MathEngine }

func (engineResolver) GetGPUWeight(string) backend.DevicePtr { return nil }
func (engineResolver) HasWeight(string) bool                 { return false }
func (engineResolver) GetTensor(name string) ([]float32, error) {
	return nil, fmt.Errorf("engineResolver holds no weights (asked for %q)", name)
}

// TODO: add comment
func withEngine(ctx core.GPUContext, eng backend.MathEngine) core.GPUContext {
	if eng != nil && getMathEngine(ctx) == nil {
		ctx.Weights = engineResolver{eng: eng}
	}
	return ctx
}

func getMathEngine(ctx core.GPUContext) backend.MathEngine {
	if er, ok := ctx.Weights.(engineResolver); ok {
		return er.eng
	}
	return ops.MathEngine(ctx)
}
