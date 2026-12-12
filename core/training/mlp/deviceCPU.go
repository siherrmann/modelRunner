package mlp

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/model"
)

// cpuTensor is a host buffer.
type cpuTensor struct{ d []float32 }

// Len implements Tensor.
func (t *cpuTensor) Len() int { return len(t.d) }

// CPU is the pure-Go reference device. Its arithmetic mirrors gpuer's training kernels
// (platform/*/training_elementwise, training_optim) so it doubles as their test oracle.
type CPU struct{}

// NewCPU returns the reference device.
func NewCPU() *CPU { return &CPU{} }

func ct(t Tensor) *cpuTensor {
	c, ok := t.(*cpuTensor)
	if !ok {
		panic(fmt.Sprintf("train: tensor %T does not belong to the CPU device", t))
	}
	return c
}

// Name implements Device.
func (*CPU) Name() string { return "cpu" }

// Alloc implements Device.
func (*CPU) Alloc(n int) (Tensor, error) {
	if n < 0 {
		return nil, fmt.Errorf("alloc of %d values", n)
	}
	return &cpuTensor{d: make([]float32, n)}, nil
}

// Upload implements Device.
func (*CPU) Upload(t Tensor, data []float32) error {
	c := ct(t)
	if len(data) > len(c.d) {
		return fmt.Errorf("upload of %d values into a tensor of %d", len(data), len(c.d))
	}
	copy(c.d, data)
	return nil
}

// Download implements Device.
func (*CPU) Download(t Tensor, out []float32) error {
	c := ct(t)
	if len(out) > len(c.d) {
		return fmt.Errorf("download of %d values from a tensor of %d", len(out), len(c.d))
	}
	copy(out, c.d)
	return nil
}

// MatMul implements Device (float64 accumulation per output element).
func (*CPU) MatMul(a, b, c Tensor, m, n, k int, transA, transB bool) error {
	A, B, C := ct(a).d, ct(b).d, ct(c).d
	if len(A) < m*k || len(B) < k*n || len(C) < m*n {
		return fmt.Errorf("matmul %dx%dx%d: tensor too small", m, n, k)
	}
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s float64
			for p := 0; p < k; p++ {
				var av, bv float32
				if transA {
					av = A[p*m+i]
				} else {
					av = A[i*k+p]
				}
				if transB {
					bv = B[j*k+p]
				} else {
					bv = B[p*n+j]
				}
				s += float64(av) * float64(bv)
			}
			C[i*n+j] = float32(s)
		}
	}
	return nil
}

// BiasAddRows implements Device.
func (*CPU) BiasAddRows(y, b Tensor, rows, cols int) error {
	Y, Bv := ct(y).d, ct(b).d
	for i := 0; i < rows*cols; i++ {
		Y[i] += Bv[i%cols]
	}
	return nil
}

// ActValue is act(x) exactly as gpuer's mgt_act_fwd.
func ActValue(x float32, act model.TabularActivation) float32 {
	switch act {
	case model.TABULAR_ACT_SILU:
		return x / (1 + float32(math.Exp(float64(-x))))
	case model.TABULAR_ACT_GELU:
		return 0.5 * x * (1 + float32(math.Erf(float64(x)*0.70710678118654752)))
	case model.TABULAR_ACT_GELU_TANH:
		u := 0.79788456080286536 * (float64(x) + 0.044715*float64(x)*float64(x)*float64(x))
		return 0.5 * x * (1 + float32(math.Tanh(u)))
	case model.TABULAR_ACT_RELU:
		if x > 0 {
			return x
		}
		return 0
	default:
		return 1 / (1 + float32(math.Exp(float64(-x))))
	}
}

// ActGrad is act'(x) exactly as gpuer's mgt_act_grad.
func ActGrad(x float32, act model.TabularActivation) float32 {
	xf := float64(x)
	switch act {
	case model.TABULAR_ACT_SILU:
		s := 1 / (1 + math.Exp(-xf))
		return float32(s * (1 + xf*(1-s)))
	case model.TABULAR_ACT_GELU:
		cdf := 0.5 * (1 + math.Erf(xf*0.70710678118654752))
		pdf := math.Exp(-0.5*xf*xf) * 0.39894228040143268
		return float32(cdf + xf*pdf)
	case model.TABULAR_ACT_GELU_TANH:
		const c = 0.79788456080286536
		u := c * (xf + 0.044715*xf*xf*xf)
		th := math.Tanh(u)
		return float32(0.5*(1+th) + 0.5*xf*(1-th*th)*c*(1+3*0.044715*xf*xf))
	case model.TABULAR_ACT_RELU:
		if x > 0 {
			return 1
		}
		return 0
	default:
		s := 1 / (1 + math.Exp(-xf))
		return float32(s * (1 - s))
	}
}

// ActFwd implements Device.
func (*CPU) ActFwd(x, y Tensor, n int, act model.TabularActivation) error {
	X, Y := ct(x).d, ct(y).d
	for i := 0; i < n; i++ {
		Y[i] = ActValue(X[i], act)
	}
	return nil
}

// ActBwd implements Device.
func (*CPU) ActBwd(x, dy, dx Tensor, n int, act model.TabularActivation) error {
	X, DY, DX := ct(x).d, ct(dy).d, ct(dx).d
	for i := 0; i < n; i++ {
		DX[i] = DY[i] * ActGrad(X[i], act)
	}
	return nil
}

// ColSum implements Device.
func (*CPU) ColSum(dy, g Tensor, rows, cols int) error {
	DY, G := ct(dy).d, ct(g).d
	for c := 0; c < cols; c++ {
		var s float32
		for r := 0; r < rows; r++ {
			s += DY[r*cols+c]
		}
		G[c] = s
	}
	return nil
}

// AdamWStep implements Device, as gpuer's adamw_step_kernel.
func (*CPU) AdamWStep(w, g, m, v Tensor, n int, p AdamW, step int) error {
	W, Gv, M, V := ct(w).d, ct(g).d, ct(m).d, ct(v).d
	bc1 := float32(1 - math.Pow(float64(p.Beta1), float64(step)))
	bc2 := float32(1 - math.Pow(float64(p.Beta2), float64(step)))
	for i := 0; i < n; i++ {
		gi := Gv[i]
		mi := p.Beta1*M[i] + (1-p.Beta1)*gi
		vi := p.Beta2*V[i] + (1-p.Beta2)*gi*gi
		M[i], V[i] = mi, vi
		upd := (mi / bc1) / (float32(math.Sqrt(float64(vi/bc2))) + p.Eps)
		W[i] -= p.LR * (upd + p.WeightDecay*W[i])
	}
	return nil
}

// Sync implements Device.
func (*CPU) Sync() error { return nil }

// Free implements Device.
func (*CPU) Free(Tensor) {}

// Close implements Device.
func (*CPU) Close() error { return nil }
