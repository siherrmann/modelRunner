// Package torchtest runs PyTorch reference computations from Go tests.
//
// The reference runs in the
// shared container of gpuer/tests/torchref (same file protocol: raw little-endian float32
// tensors plus a JSON manifest, bit exact); the test is skipped when no Docker daemon is
// reachable. A reference script written for gpuer's kernel tests runs unchanged:
//
//	import torch, protocol
//	ins, p, blobs = protocol.load()
//	...
//	protocol.save(y=y, dx=x.grad)
//
// Why a torch oracle at all: a hand-derived backward and the kernel written from the same
// derivation share every misunderstanding. PyTorch autograd on the model's reference forward
// does not.
package torchtest

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/tests/torchref"
)

// Tensor is a float32 array with a shape.
type Tensor = torchref.Tensor

// T builds a Tensor.
func T(data []float32, shape ...int) Tensor { return torchref.T(data, shape...) }

// Run executes script in the reference container with the given parameters and input tensors
// and returns the tensors it passed to protocol.save. Skips when Docker is unavailable.
func Run(t *testing.T, script string, params map[string]any, inputs map[string]Tensor) map[string]Tensor {
	t.Helper()
	in := make(map[string]torchref.Tensor, len(inputs))
	for k, v := range inputs {
		in[k] = v
	}
	return torchref.Shared(t).Run(t, script, params, in)
}

// RelRMS is the relative root-mean-square error ||got-want|| / ||want||.
func RelRMS(got, want []float32) float64 {
	if len(got) != len(want) {
		return math.Inf(1)
	}
	var num, den float64
	for i := range got {
		d := float64(got[i]) - float64(want[i])
		num += d * d
		den += float64(want[i]) * float64(want[i])
	}
	return math.Sqrt(num / (den + 1e-30))
}
