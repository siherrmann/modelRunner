package encoder

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// TODO: add comment
func BuildMeanPoolWeights(mask []float32) ([]float32, error) {
	if len(mask) == 0 {
		return nil, fmt.Errorf("encoder: BuildMeanPoolWeights: empty mask")
	}
	var sum float32
	for _, m := range mask {
		sum += m
	}
	if sum <= 0 {
		return nil, fmt.Errorf("encoder: BuildMeanPoolWeights: mask has no valid (non-zero) positions")
	}
	weights := make([]float32, len(mask))
	for i, m := range mask {
		weights[i] = m / sum
	}
	return weights, nil
}

// TODO: add comment
func SelectCLS(ctx backend.DriverContext, dHidden, dOut backend.DevicePtr, hiddenDim int) error {
	if ctx.Driver == nil {
		return fmt.Errorf("encoder: SelectCLS: nil driver in context")
	}
	return ctx.Driver.MemcpyD2D(dOut, 0, dHidden, 0, int64(hiddenDim)*4)
}
