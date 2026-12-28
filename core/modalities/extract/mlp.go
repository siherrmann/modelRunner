package extract

import (
	"github.com/siherrmann/gpuer/backend"
)

// gpuMLP is a Linear(in,4*in)+ReLU+Linear(4*in,out) block -- the exact
// shape every GLiNER/GLiREL MLP in these checkpoints uses (project_start,
// project_end, out_project, prompt_rep_layer all share this structure;
// dropout is a no-op at inference and is omitted) -- with its weights
// uploaded to the device ONCE at load time (see load.go/glirel_load.go)
// rather than re-read from host memory on every request.
type gpuMLP struct {
	dW1, dB1 backend.DevicePtr // [MidDim, InDim], [MidDim]
	dW2, dB2 backend.DevicePtr // [OutDim, MidDim], [OutDim]
	InDim    int
	MidDim   int
	OutDim   int
}

// TODO: add comment
func newGPUMLP(drv backend.GPUDriver, w1, b1, w2, b2 []float32, inDim, midDim, outDim int) (gpuMLP, error) {
	dW1, err := uploadFloat32(drv, w1)
	if err != nil {
		return gpuMLP{}, err
	}
	dB1, err := uploadFloat32(drv, b1)
	if err != nil {
		return gpuMLP{}, err
	}
	dW2, err := uploadFloat32(drv, w2)
	if err != nil {
		return gpuMLP{}, err
	}
	dB2, err := uploadFloat32(drv, b2)
	if err != nil {
		return gpuMLP{}, err
	}
	return gpuMLP{dW1: dW1, dB1: dB1, dW2: dW2, dB2: dB2, InDim: inDim, MidDim: midDim, OutDim: outDim}, nil
}

func (p gpuMLP) close(drv backend.GPUDriver) {
	_ = drv.Free(p.dW1)
	_ = drv.Free(p.dB1)
	_ = drv.Free(p.dW2)
	_ = drv.Free(p.dB2)
}

// TODO: add comment
