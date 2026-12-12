// Package ops holds the trainable building blocks: every Op is a hand-written
// forward and backward pair. There is no tape and no autograd -- the graph is
// static, so each op knows exactly how to push a gradient back through itself.
//
// Adding a layer type for a new architecture means implementing Op here (or
// anywhere: the graph only sees the interface), writing its gradient check in
// the op's test, and registering a builder in package arch. Nothing in the
// executor changes.
package ops

import "github.com/siherrmann/modelrunner/core/training/tensor"

// Param is a named weight an op owns. Frozen base weights usually are not
// Params at all (they live behind Weight / RowSource so they can stay
// quantized); a Param is something that can carry a gradient: LoRA matrices,
// norm scales, biases, or a dense weight being fully fine-tuned.
type Param struct {
	Name      string
	W         *tensor.T
	G         *tensor.T // gradient accumulator, allocated lazily by EnsureGrad
	Trainable bool
}

// EnsureGrad allocates the gradient buffer if needed.
func (p *Param) EnsureGrad() *tensor.T {
	if p.G == nil {
		p.G = tensor.New(p.W.Shape...)
	}
	p.G.Host()  // a device op may have accumulated into it
	p.G.Touch() // the caller is about to write the host copy
	return p.G
}

// ZeroGrad clears the accumulated gradient.
func (p *Param) ZeroGrad() {
	if p.G != nil {
		p.G.Zero()
	}
}

// Op is one differentiable node.
//
// Forward must be a pure function of its inputs and parameters: the executor
// may call it a second time during backward to rebuild activations
// (gradient checkpointing), and the result must be identical.
type Op interface {
	// Kind is a stable identifier ("linear", "rmsnorm", ...).
	Kind() string
	// Params lists every parameter the op owns, trainable or not.
	Params() []*Param
	// Forward computes the output. saved is private state handed back to
	// Backward (statistics, masks); it may be nil.
	Forward(in []*tensor.T) (out *tensor.T, saved any)
	// Backward returns one gradient per input (nil for an input that has no
	// gradient, e.g. token ids, or one that bc.NeedIn says is not wanted), and
	// accumulates into the gradients of the op's trainable Params.
	Backward(bc *BackCtx, dOut *tensor.T) []*tensor.T
}

// BackCtx is everything Backward needs from the forward pass.
type BackCtx struct {
	In     []*tensor.T
	Out    *tensor.T
	Saved  any
	NeedIn []bool // NeedIn[i]: the caller wants dIn[i]; false lets the op skip that work
}

// Need reports whether input i's gradient is wanted.
func (bc *BackCtx) Need(i int) bool {
	return i < len(bc.NeedIn) && bc.NeedIn[i]
}

// Weight is a frozen (or dense-trainable) projection matrix W of shape
// [Out, In], stored the way GGUF stores it: one row per output feature.
//
// This is the backend seam. A dense float32 matrix, a lazily dequantized
// Q4_K tensor and a GPU-resident buffer are all a Weight; Linear never
// knows which.
type Weight interface {
	Out() int
	In() int
	// MulT computes y[m,Out] = x[m,In] . W^T.
	MulT(x []float32, m int, y []float32)
	// MulBack computes dx[m,In] = dy[m,Out] . W (overwriting dx).
	MulBack(dy []float32, m int, dx []float32)
}

// GradWeight is a Weight that can also receive dW, for full fine-tuning of a
// dense matrix. Quantized weights do not implement it.
type GradWeight interface {
	Weight
	Param() *Param
}

// RowSource is a table of rows indexed by id: an embedding matrix that may be
// far too large to hold as float32 (262k x 2560 is 2.6 GB).
type RowSource interface {
	Rows() int
	Dim() int
	Row(i int, dst []float32)
}
