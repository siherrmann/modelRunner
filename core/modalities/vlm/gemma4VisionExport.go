package vlm

import (
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

// Gemma4ResizeTarget is the exported form of gemma4ResizeTarget.
func Gemma4ResizeTarget(height, width, patchSize, maxSoftTokens, poolingKernelSize int) (targetH, targetW int) {
	return gemma4ResizeTarget(height, width, patchSize, maxSoftTokens, poolingKernelSize)
}

// GPUContext returns the core.GPUContext (with the weight manager wired) that
// EncodeRaw/Project require.
func (v *Gemma4VisionEncoder) GPUContext(stream backend.Stream) core.GPUContext {
	return v.gpuCtx(stream)
}
