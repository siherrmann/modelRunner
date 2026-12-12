package graphs

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// QWeight is a matrix weight in the encoding the compiled GEMM consumes
// directly: W holds the rows of the [out, in] matrix, each row stored as
// blocks of Quant (plain float32/float16 rows for the unquantised encodings).
type QWeight struct {
	W     backend.DevicePtr
	Quant gprogram.VMQuantType
}

// Linear is y = x W^T + b with a possibly block-quantised W and an optional
// float32 bias.
type Linear struct {
	W QWeight
	B backend.DevicePtr
}

// QuantRowBytes returns the size in bytes of one row of k values in the given
// encoding, or an error for an encoding the compiled GEMM kernels do not
// implement or a row length that is not a whole number of blocks.
func QuantRowBytes(q gprogram.VMQuantType, k int) (int, error) {
	block := func(values, bytes int) (int, error) {
		if k <= 0 || k%values != 0 {
			return 0, fmt.Errorf("row length %d is not a multiple of the %d-value block of quant %d", k, values, q)
		}
		return k / values * bytes, nil
	}
	switch q {
	case gprogram.QUANT_FP_32:
		return k * 4, nil
	case gprogram.QUANT_FP_16, gprogram.QUANT_BF_16:
		return k * 2, nil
	case gprogram.QUANT_Q_4_0:
		return block(32, 18)
	case gprogram.QUANT_Q_8_0:
		return block(32, 34)
	case gprogram.QUANT_Q_4_K:
		return block(256, 144)
	case gprogram.QUANT_Q_5_K:
		return block(256, 176)
	case gprogram.QUANT_Q_6_K:
		return block(256, 210)
	}
	return 0, fmt.Errorf("quant type %d has no compiled GEMM kernel", q)
}

// reqWeight returns the pool offset of a weight that must exist; an absent
// weight fails the build instead of reading as zeros.
func (g *Builder) reqWeight(name string, ptr backend.DevicePtr) uint64 {
	if ptr == nil {
		g.fail("%s: weight is missing", name)
		return 0
	}
	return g.wOff(name, ptr)
}

// Linear emits out[rows, n] = in[rows, k] x W^T (+ bias). The weight size is
// checked against rows of n x k values in the weight's own encoding, so a tensor
// of the wrong shape or quant type is an error rather than a misread buffer.
func (g *Builder) Linear(name string, in ggraph.TensorID, l Linear, rows, k, n int) ggraph.TensorID {
	out := g.P.Tensor(name, rows*n)
	g.P.Touch(in)
	if l.W.W != nil {
		rowBytes, err := QuantRowBytes(l.W.Quant, k)
		switch {
		case err != nil:
			g.fail("%s: %w", name, err)
		case l.W.W.Size() != int64(n)*int64(rowBytes):
			g.fail("%s: weight holds %d bytes, a %dx%d matrix of quant %d needs %d", name, l.W.W.Size(), n, k, l.W.Quant, int64(n)*int64(rowBytes))
		}
	}
	wo := g.reqWeight(name+".w", l.W.W)
	if g.Emitting() {
		g.KB.QuantizedGEMM(g.Off(in), wo, g.Off(out), rows, k, n, l.W.Quant)
	}
	g.P.Op()
	if l.B != nil {
		g.addBiasInPlace(name+".bias", out, l.B, rows, n)
	}
	return out
}

// addBiasInPlace adds a float32 bias row to every row of t.
func (g *Builder) addBiasInPlace(name string, t ggraph.TensorID, bias backend.DevicePtr, rows, cols int) {
	g.P.Touch(t)
	bo := g.reqWeight(name, bias)
	if g.Emitting() {
		g.KB.AddBias(g.Off(t), bo, g.Off(t), rows, cols)
	}
	g.P.Op()
}
