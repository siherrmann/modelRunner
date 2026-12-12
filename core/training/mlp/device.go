// Package mlp trains small dense networks (MLPs) on gpuer's training kernels: forward and
// backward passes, AdamW, binary / regression / multi-class losses, feature standardization and
// early stopping. Models are saved as safetensors and run with modalities/tabular.
//
// Two devices implement the same Device interface:
//
//	GPU  gpuer's MathEngine: MatMulCustom plus the training kernels activation_fwd/activation_bwd, bias_add_rows,
//	     colsum_acc, fill and adamw_step (Metal, CUDA, ROCm)
//	CPU  a pure-Go reference implementation of exactly the same arithmetic; gpuer's CPU backend has
//	     no training kernels. It is also the oracle the GPU device is tested against.
package mlp

import (
	"github.com/siherrmann/modelrunner/model"
)

// Tensor is a device buffer of float32 values.
type Tensor interface {
	Len() int
}

// AdamW holds the optimizer hyper-parameters.
type AdamW struct {
	LR, Beta1, Beta2, Eps, WeightDecay float32
}

// DefaultAdamW returns lr 1e-3, betas 0.9/0.999, eps 1e-8, weight decay 1e-4.
func DefaultAdamW() AdamW {
	return AdamW{LR: 1e-3, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: 1e-4}
}

// Device is the small set of row-major float32 tensor operations a dense network needs.
type Device interface {
	// Name identifies the device ("cpu", "metal", ...).
	Name() string
	// Alloc returns a zeroed tensor of n values.
	Alloc(n int) (Tensor, error)
	// Upload copies data into t (len(data) <= t.Len()).
	Upload(t Tensor, data []float32) error
	// Download copies the first len(out) values of t into out.
	Download(t Tensor, out []float32) error
	// MatMul computes c[m,n] = op(a) * op(b), op(x) = x or x^T, overwriting c.
	MatMul(a, b, c Tensor, m, n, k int, transA, transB bool) error
	// BiasAddRows adds b[cols] to every row of y[rows, cols].
	BiasAddRows(y, b Tensor, rows, cols int) error
	// ActFwd computes y = act(x) for n values.
	ActFwd(x, y Tensor, n int, act model.TabularActivation) error
	// ActBwd computes dx = dy * act'(x) for n values.
	ActBwd(x, dy, dx Tensor, n int, act model.TabularActivation) error
	// ColSum computes g[cols] = sum over rows of dy[rows, cols], overwriting g.
	ColSum(dy, g Tensor, rows, cols int) error
	// AdamWStep updates w with gradient g and moments m, v (step counts from 1).
	AdamWStep(w, g, m, v Tensor, n int, p AdamW, step int) error
	// Sync waits for all queued work.
	Sync() error
	// Free releases a tensor.
	Free(t Tensor)
	// Close releases the device.
	Close() error
}
