package encoder

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// TODO: add comment
func BuildLookaheadMaskBias(drv backend.GPUDriver, seqLen, lookahead int) (backend.DevicePtr, error) {
	const maskedBias = float32(-1e9)
	bias := make([]float32, seqLen*seqLen)
	for i := 0; i < seqLen; i++ {
		for j := i + lookahead + 1; j < seqLen; j++ {
			bias[i*seqLen+j] = maskedBias
		}
	}

	buf := make([]byte, len(bias)*4)
	for i, v := range bias {
		bits := math.Float32bits(v)
		buf[i*4] = intconv.Wrap[byte](bits)
		buf[i*4+1] = intconv.Wrap[byte](bits >> 8)
		buf[i*4+2] = intconv.Wrap[byte](bits >> 16)
		buf[i*4+3] = byte(bits >> 24)
	}

	d, err := drv.Alloc(int64(len(buf)))
	if err != nil {
		return nil, fmt.Errorf("alloc lookahead mask: %w", err)
	}
	if err := drv.MemcpyH2D(d, buf); err != nil {
		_ = drv.Free(d)
		return nil, fmt.Errorf("upload lookahead mask: %w", err)
	}
	return d, nil
}
