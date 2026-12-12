package ops

import "github.com/siherrmann/modelrunner/core/training/tensor"

// Dev is the backend-agnostic device the DevOp implementations launch kernels on.
// The implementation (package gpu) owns the buffers, uploads host tensors on first
// use and tracks every transient allocation so a run can be checked for leaks.
//
// Tensors passed as kernel arguments are device buffers (uploaded if the host copy
// is newer); int32 / uint32 / float32 arguments are scalars passed by value.
type Dev interface {
	// Alloc returns a transient device tensor with undefined contents.
	Alloc(shape ...int) *tensor.T
	// Zeros returns a transient device tensor filled with zeros.
	Zeros(shape ...int) *tensor.T
	// Launch runs a named kernel. Grid and block are in blocks / threads.
	Launch(kernel string, grid, block [3]int, args ...any) error
	// MatMul computes c[m,n] = op(a) . op(b) (c overwritten), natural strides:
	// a is [m,k] (or [k,m] when transA), b is [k,n] (or [n,k] when transB).
	MatMul(c, a, b *tensor.T, m, n, k int, transA, transB bool) error
	// Gemm is the batched, strided product of GemmArgs on sub-matrices of device tensors.
	Gemm(g GemmArgs) error
	// Add returns a new transient tensor a+b (either operand may live on the host).
	Add(a, b *tensor.T) *tensor.T
	// AddInto does dst += src on the device (dst becomes device-authoritative).
	AddInto(dst, src *tensor.T) error
	// MarkWritten records that a kernel wrote t on the device (its host copy is stale).
	MarkWritten(t *tensor.T)
}

// DevOp is an Op that also runs on the device. ForwardDev / BackwardDev mirror
// Forward / Backward: they allocate their outputs with d, launch kernels, and
// return. Saved state that owns device tensors must implement Releaser.
//
// An op without DevOp still works on a device run: the executor downloads its
// inputs, runs the host implementation, and the next device op uploads the result.
type DevOp interface {
	Op
	ForwardDev(d Dev, in []*tensor.T) (out *tensor.T, saved any)
	BackwardDev(d Dev, bc *BackCtx, dOut *tensor.T) []*tensor.T
}

// Releaser is implemented by saved state holding device tensors.
type Releaser interface{ Release() }

// DevWeight is a Weight whose products can run on the device without a host round
// trip. MulTDev returns y[m,Out] = x[m,In] . W^T; MulBackDev returns dx[m,In] =
// dy[m,Out] . W. Both take and return device (or host, lazily uploaded) tensors.
type DevWeight interface {
	Weight
	MulTDev(d Dev, x *tensor.T, m int) *tensor.T
	MulBackDev(d Dev, dy *tensor.T, m int) *tensor.T
}

// BF16Pinner is implemented by device weights that can hold a bf16 copy of the whole matrix for the duration of a call sequence: the products
// then run on it directly instead of decoding the (quantised) rows again for every call. The LM head uses it: every row chunk of the logits
// would otherwise re-decode the 262144-row matrix. release frees the copy (a no-op when the weight could not be pinned).
type BF16Pinner interface {
	PinBF16() (release func())
}

// GemmArgs describes one (batched) matrix product on sub-matrices of device tensors:
//
//	C[b] (+)= op(A[b]) . op(B[b/BDiv])    for b in [0, Batch)
//
// Element offsets address into the tensors; leading dimensions are row strides in elements. It exists
// for attention, which multiplies slices of q/k/v/o (one head, one chunk of rows) without copying them.
type GemmArgs struct {
	A, B, C                    *tensor.T
	AOff, BOff, COff           int
	M, N, K                    int
	LDA, LDB, LDC              int
	TransA, TransB, Accumulate bool
	// Precise splits every operand into two bf16 parts and sums three products, for about 16 bits of mantissa
	// instead of 8 at three times the work (attention, where dS is a difference of near-equal terms).
	Precise                                bool
	Batch, StrideA, StrideB, StrideC, BDiv int
}

// LoRAFolder is implemented by device weights that fold a LoRA adapter (A [r,in], B [out,r], scale) into the projection products: forward
// y = x W^T + scale (x A^T) B^T in one multiply, backward dx = dy W + dt A (dt = scale dy B) in one multiply with dB / dA accumulated into
// the given gradient buffers. ok=false means the shapes do not qualify and the caller runs the unfused ops.
type LoRAFolder interface {
	DevWeight
	LoRAForwardDev(d Dev, x *tensor.T, m int, a, b *tensor.T, scale float32) (y, t *tensor.T, ok bool)
	LoRABackwardDev(d Dev, dy, x, t *tensor.T, m int, a, b, gA, gB *tensor.T, scale float32, needDX bool) (dx *tensor.T, ok bool)
}
