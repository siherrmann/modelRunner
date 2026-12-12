package extract

import (
	"github.com/siherrmann/gpuer/backend"
)

// This file holds the GPU-resident building blocks GLiNER's and GLiREL's
// pipelines (predict.go, glirel_predict.go, spanrep.go, lstm.go) share.
// Every one of them takes and returns backend.DevicePtr, not host []float32 slices. Since T3b the scores are decoded on the device too
// (SpanNMS = threshold + greedy NMS, ThresholdCompact for the relation scores): only the kept spans / relations come back.

// TODO: add comment
func uploadFloat32(drv backend.GPUDriver, v []float32) (backend.DevicePtr, error) {
	return backend.AllocSlice(drv, v)
}

func uploadInt32(drv backend.GPUDriver, v []int32) (backend.DevicePtr, error) {
	return backend.AllocSlice(drv, v)
}

// TODO: add comment
func downloadFloat32(drv backend.GPUDriver, p backend.DevicePtr, n int) ([]float32, error) {
	out := make([]float32, n)
	if err := backend.ReadSlice(drv, p, out); err != nil {
		return nil, err
	}
	return out, nil
}
