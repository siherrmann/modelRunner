package extract

import (
	"github.com/siherrmann/gpuer/backend"
)

// gpuLSTMWeights holds one direction's weights for a single-layer LSTM,
// uploaded to the device once at load time, in PyTorch's own layout:
// weightIH/weightHH are [4*hidden, inputSize]/[4*hidden, hidden] with the
// four gates concatenated in PyTorch's fixed order (input, forget,
// cell/candidate, output); biasIH/biasHH are [4*hidden] each.
type gpuLSTMWeights struct {
	dWeightIH, dWeightHH, dBiasIH, dBiasHH backend.DevicePtr
	HiddenDim                              int
	InputDim                               int
}

func newGPULSTMWeights(drv backend.GPUDriver, weightIH, weightHH, biasIH, biasHH []float32, hiddenDim, inputDim int) (gpuLSTMWeights, error) {
	dWeightIH, err := uploadFloat32(drv, weightIH)
	if err != nil {
		return gpuLSTMWeights{}, err
	}
	dWeightHH, err := uploadFloat32(drv, weightHH)
	if err != nil {
		return gpuLSTMWeights{}, err
	}
	dBiasIH, err := uploadFloat32(drv, biasIH)
	if err != nil {
		return gpuLSTMWeights{}, err
	}
	dBiasHH, err := uploadFloat32(drv, biasHH)
	if err != nil {
		return gpuLSTMWeights{}, err
	}
	return gpuLSTMWeights{
		dWeightIH: dWeightIH, dWeightHH: dWeightHH, dBiasIH: dBiasIH, dBiasHH: dBiasHH,
		HiddenDim: hiddenDim, InputDim: inputDim,
	}, nil
}

func (w gpuLSTMWeights) close(drv backend.GPUDriver) {
	_ = drv.Free(w.dWeightIH)
	_ = drv.Free(w.dWeightHH)
	_ = drv.Free(w.dBiasIH)
	_ = drv.Free(w.dBiasHH)
}

// TODO: add comment
