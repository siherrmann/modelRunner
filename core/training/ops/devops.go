package ops

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Device implementations (ForwardDev / BackwardDev) of the trainer's ops. Each one
// mirrors its host Forward/Backward in delta.go, norm.go, ... and launches the
// kernels in gpuer/platform/*/shaders/training_*.{hip,cu,metal}. The host op stays the
// reference and the fallback; parity is tested in trainer/gpu.
//
// Rules for every function here:
//   - outputs and temporaries come from d.Alloc / d.Zeros and are freed with Free()
//     as soon as the last kernel that reads them has been queued (the device runs a
//     single stream in order, so a pooled buffer reused by a later kernel is safe);
//   - never return an input tensor as an output (the executor frees outputs);
//   - parameter gradients accumulate into Param.G on the device and are then marked
//     written, so the optimizer's Host() downloads them.

// AsDevOp returns op's device implementation when it has one that applies to this
// instance (SupportsDevice reports false for configurations without a kernel).
func AsDevOp(op Op) (DevOp, bool) {
	d, ok := op.(DevOp)
	if !ok {
		return nil, false
	}
	if c, ok := op.(interface{ SupportsDevice() bool }); ok && !c.SupportsDevice() {
		return nil, false
	}
	return d, true
}

var block256 = [3]int{256, 1, 1}

func g1(n int) [3]int {
	g := (n + 255) / 256
	if g < 1 {
		g = 1
	}
	if g > 65535 {
		g = 65535
	}
	return [3]int{g, 1, 1}
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}

// launch1D runs a grid-stride kernel over n elements.
func launch1D(d Dev, kernel string, n int, args ...any) {
	must(d.Launch(kernel, g1(n), block256, args...))
}

// gradDev returns p's gradient buffer ready for a device kernel to accumulate into.
func gradDev(p *Param) *tensor.T {
	if p.G == nil {
		p.G = tensor.New(p.W.Shape...)
	}
	return p.G
}

// tensorRelease is a Releaser over a list of device tensors.
type tensorRelease []*tensor.T

func (r tensorRelease) Release() {
	for _, t := range r {
		t.Free()
	}
}

func actCode(k ActKind) int32 {
	switch k {
	case ActSiLU:
		return 0
	case ActGELU:
		return 1
	case ActGELUTanh:
		return 2
	case ActReLU:
		return 3
	case ActSigmoid:
		return 4
	}
	panic(fmt.Sprintf("ops: unknown activation %q", k))
}

// ---- pointwise ----------------------------------------------------------------

func (a *Act) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	y := d.Alloc(in[0].Shape...)
	launch1D(d, "activation_fwd_kernel", y.Size(), in[0], y, intconv.To[int32](y.Size()), actCode(a.Fn))
	return y, nil
}

func (a *Act) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	dx := d.Alloc(dy.Shape...)
	launch1D(d, "activation_bwd_kernel", dx.Size(), bc.In[0], dy, dx, intconv.To[int32](dx.Size()), actCode(a.Fn))
	return []*tensor.T{dx}
}

func (g *GLU) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	y := d.Alloc(in[0].Shape...)
	launch1D(d, "glu_fwd_kernel", y.Size(), in[0], in[1], y, intconv.To[int32](y.Size()), actCode(g.Act))
	return y, nil
}

func (g *GLU) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	dg, du := d.Alloc(dy.Shape...), d.Alloc(dy.Shape...)
	launch1D(d, "glu_bwd_kernel", dg.Size(), bc.In[0], bc.In[1], dy, dg, du, intconv.To[int32](dg.Size()), actCode(g.Act))
	return []*tensor.T{dg, du}
}

func (s *Softcap) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	y := d.Alloc(in[0].Shape...)
	launch1D(d, "softcap_fwd_kernel", y.Size(), in[0], y, intconv.To[int32](y.Size()), s.Cap)
	return y, nil
}

func (s *Softcap) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	dx := d.Alloc(dy.Shape...)
	launch1D(d, "softcap_bwd_kernel", dx.Size(), bc.Out, dy, dx, intconv.To[int32](dx.Size()), s.Cap)
	return []*tensor.T{dx}
}

func (m *Mul) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	y := d.Alloc(in[0].Shape...)
	launch1D(d, "mul_fwd_kernel", y.Size(), in[0], in[1], y, intconv.To[int32](y.Size()))
	return y, nil
}

func (m *Mul) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	da, db := d.Alloc(dy.Shape...), d.Alloc(dy.Shape...)
	launch1D(d, "mul_bwd_kernel", da.Size(), bc.In[0], bc.In[1], dy, da, db, intconv.To[int32](da.Size()))
	return []*tensor.T{da, db}
}

func (s *Scale) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	y := d.Alloc(in[0].Shape...)
	launch1D(d, "scale_kernel", y.Size(), in[0], y, intconv.To[int32](y.Size()), s.Factor)
	return y, nil
}

func (s *Scale) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	dx := d.Alloc(dy.Shape...)
	launch1D(d, "scale_kernel", dx.Size(), dy, dx, intconv.To[int32](dx.Size()), s.Factor)
	return []*tensor.T{dx}
}

func (a *Add) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	y := d.Add(in[0], in[1])
	for _, o := range in[2:] {
		next := d.Add(y, o)
		y.Free()
		y = next
	}
	return y, nil
}

func (a *Add) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	out := make([]*tensor.T, len(bc.In))
	for i := range out {
		if bc.Need(i) {
			out[i] = dy // shared on purpose; the executor reference-counts it
		}
	}
	return out
}

func (l *LastRow) SupportsDevice() bool { return false }

// ---- slicing ------------------------------------------------------------------

func (s *SliceCols) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	y := d.Alloc(x.Rows(), s.Len)
	launch1D(d, "slice_cols_fwd_kernel", y.Size(), x, y, intconv.To[int32](x.Rows()), intconv.To[int32](x.Cols()), intconv.To[int32](s.Start), intconv.To[int32](s.Len))
	return y, nil
}

func (s *SliceCols) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	dx := d.Alloc(x.Shape...)
	launch1D(d, "slice_cols_bwd_kernel", dx.Size(), dy, dx, intconv.To[int32](x.Rows()), intconv.To[int32](x.Cols()), intconv.To[int32](s.Start), intconv.To[int32](s.Len))
	return []*tensor.T{dx}
}

func (h *HeadSlice) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	y := d.Alloc(x.Rows(), h.NHeads*h.Len)
	launch1D(d, "head_slice_fwd_kernel", y.Size(), x, y, intconv.To[int32](x.Rows()), intconv.To[int32](h.NHeads), intconv.To[int32](h.Stride), intconv.To[int32](h.Offset), intconv.To[int32](h.Len))
	return y, nil
}

func (h *HeadSlice) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	dx := d.Alloc(x.Shape...)
	launch1D(d, "head_slice_bwd_kernel", dx.Size(), dy, dx, intconv.To[int32](x.Rows()), intconv.To[int32](h.NHeads), intconv.To[int32](h.Stride), intconv.To[int32](h.Offset), intconv.To[int32](h.Len))
	return []*tensor.T{dx}
}

// ---- norms --------------------------------------------------------------------

func (n *RMSNorm) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	groups := x.Size() / n.Dim
	y, inv := d.Alloc(x.Shape...), d.Alloc(groups)
	w, hasW := n.devWeight(inv)
	must(d.Launch("rmsnorm_fwd_kernel", [3]int{groups, 1, 1}, block256, x, w, y, inv, intconv.To[int32](n.Dim), n.Eps, n.Offset, hasW))
	return y, tensorRelease{inv}
}

// devWeight returns the weight tensor, or a harmless stand-in when the norm is unscaled.
func (n *RMSNorm) devWeight(standIn *tensor.T) (*tensor.T, int32) {
	if n.Weight == nil {
		return standIn, 0
	}
	return n.Weight.W, 1
}

func (n *RMSNorm) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	inv := bc.Saved.(tensorRelease)[0]
	groups := x.Size() / n.Dim
	w, hasW := n.devWeight(inv)
	var dx *tensor.T
	if bc.Need(0) {
		dx = d.Alloc(x.Shape...)
		must(d.Launch("rmsnorm_bwd_kernel", [3]int{groups, 1, 1}, block256, x, w, inv, dy, dx, intconv.To[int32](n.Dim), n.Offset, hasW))
	}
	if n.Weight != nil && n.Weight.Trainable {
		g := gradDev(n.Weight)
		must(d.Launch("rmsnorm_dw_kernel", [3]int{(n.Dim + 255) / 256, 1, 1}, block256, x, inv, dy, g, intconv.To[int32](groups), intconv.To[int32](n.Dim)))
		d.MarkWritten(g)
	}
	return []*tensor.T{dx}
}

func (n *L2Norm) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	groups := x.Size() / n.Dim
	y, inv := d.Alloc(x.Shape...), d.Alloc(groups)
	must(d.Launch("l2norm_fwd_kernel", [3]int{groups, 1, 1}, block256, x, y, inv, intconv.To[int32](n.Dim), n.Eps))
	return y, tensorRelease{inv}
}

func (n *L2Norm) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	inv := bc.Saved.(tensorRelease)[0]
	dx := d.Alloc(x.Shape...)
	must(d.Launch("l2norm_bwd_kernel", [3]int{x.Size() / n.Dim, 1, 1}, block256, x, inv, dy, dx, intconv.To[int32](n.Dim)))
	return []*tensor.T{dx}
}

func (n *GatedRMSNorm) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	o, z := in[0], in[1]
	groups := o.Size() / n.D
	y, inv := d.Alloc(o.Shape...), d.Alloc(groups)
	must(d.Launch("gated_rmsnorm_fwd_kernel", [3]int{groups, 1, 1}, block256, o, z, n.Weight.W, y, inv, intconv.To[int32](n.D), n.Eps))
	return y, tensorRelease{inv}
}

func (n *GatedRMSNorm) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	o, z := bc.In[0], bc.In[1]
	inv := bc.Saved.(tensorRelease)[0]
	groups := o.Size() / n.D
	dO, dz := d.Alloc(o.Shape...), d.Alloc(z.Shape...)
	must(d.Launch("gated_rmsnorm_bwd_kernel", [3]int{groups, 1, 1}, block256, o, z, n.Weight.W, inv, dy, dO, dz, intconv.To[int32](n.D)))
	if n.Weight.Trainable {
		g := gradDev(n.Weight)
		must(d.Launch("gated_rmsnorm_dw_kernel", [3]int{(n.D + 255) / 256, 1, 1}, block256, o, z, inv, dy, g, intconv.To[int32](groups), intconv.To[int32](n.D)))
		d.MarkWritten(g)
	}
	return []*tensor.T{dO, dz}
}

// ---- rotary / hadamard --------------------------------------------------------

func (r *RoPE) SupportsDevice() bool { return r.Positions == nil }

func (r *RoPE) launch(d Dev, x *tensor.T, inverse int32) *tensor.T {
	y := d.Alloc(x.Shape...)
	launch1D(d, "rope_train_kernel", y.Size(), x, y, intconv.To[int32](x.Rows()), intconv.To[int32](r.NHeads), intconv.To[int32](r.HeadDim), intconv.To[int32](r.rot()),
		float32(r.Theta), intconv.To[int32](r.Style), intconv.To[int32](r.PosOffset), inverse)
	return y
}

func (r *RoPE) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) { return r.launch(d, in[0], 0), nil }

func (r *RoPE) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	if !bc.Need(0) {
		return []*tensor.T{nil}
	}
	return []*tensor.T{r.launch(d, dy, 1)}
}

func (h *Hadamard) signsTensor() *tensor.T {
	if h.signsT == nil {
		if len(h.Signs) == 0 {
			h.signsT = tensor.New(1) // never read when Mode == 0
		} else {
			h.signsT = tensor.FromData(append([]float32(nil), h.Signs...), len(h.Signs))
		}
	}
	return h.signsT
}

func (h *Hadamard) launch(d Dev, x *tensor.T, bwd int32) *tensor.T {
	w := x.Cols()
	h.check(w)
	if h.Block > 1024 {
		panic(fmt.Sprintf("hadamard %q: block %d exceeds the 1024 the kernel supports", h.Name, h.Block))
	}
	y := d.Alloc(x.Shape...)
	rows := x.Rows()
	if wd, ok := d.(HadamardWaveDev); ok && h.Block >= 32 && wd.HadamardWave() {
		// one wave per segment, no shared memory (hadamard_train_wave_kernel): 8 segments per 256-thread block
		total := rows * (w / h.Block)
		must(d.Launch("hadamard_train_wave_kernel", [3]int{(total + 7) / 8, 1, 1}, block256, x, y, h.signsTensor(),
			intconv.To[int32](w), int32(h.Block), h.Mode, h.Perm, bwd, intconv.To[int32](total)))
		return y
	}
	must(d.Launch("hadamard_train_kernel", [3]int{rows * (w / h.Block), 1, 1}, block256, x, y, h.signsTensor(),
		intconv.To[int32](w), intconv.To[int32](h.Block), h.Mode, h.Perm, bwd))
	return y
}

func (h *Hadamard) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	return h.launch(d, in[0], 0), nil
}

func (h *Hadamard) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	if !bc.Need(0) {
		return []*tensor.T{nil}
	}
	return []*tensor.T{h.launch(d, dy, 1)}
}

// ---- attention ----------------------------------------------------------------

// SupportsDevice: the chunked products take any head size and any group size.
func (a *Attention) SupportsDevice() bool { return a.NKV > 0 && a.NHeads%a.NKV == 0 }

func b2i(b bool) int32 {
	if b {
		return 1
	}
	return 0
}

func (a *Attention) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	if fd, ok := a.flashDev(d, false); ok {
		return a.forwardFlash(fd, in[0], in[1], in[2], segOf(in))
	}
	return a.forwardGemm(d, in[0], in[1], in[2], segOf(in))
}

func (a *Attention) BackwardDev(d Dev, bc *BackCtx, dO *tensor.T) []*tensor.T {
	if fd, ok := a.flashDev(d, true); ok {
		return a.backwardFlash(fd, bc, dO)
	}
	return a.backwardGemm(d, bc, dO)
}

// ---- delta net ----------------------------------------------------------------

func (c *CausalConv1D) actArg() int32 {
	if c.Act == "" {
		return -1
	}
	return actCode(c.Act)
}

func (c *CausalConv1D) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	T := x.Rows()
	y := d.Alloc(T, c.C)
	launch1D(d, "causal_conv1d_fwd_kernel", y.Size(), x, c.Weight.W, y, intconv.To[int32](T), intconv.To[int32](c.C), intconv.To[int32](c.K), c.actArg())
	return y, nil
}

func (c *CausalConv1D) BackwardDev(d Dev, bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	T := x.Rows()
	var dx *tensor.T
	if bc.Need(0) {
		dx = d.Alloc(T, c.C)
		launch1D(d, "causal_conv1d_bwd_dx_kernel", dx.Size(), x, c.Weight.W, dy, dx, intconv.To[int32](T), intconv.To[int32](c.C), intconv.To[int32](c.K), c.actArg())
	}
	if c.Weight.Trainable {
		g := gradDev(c.Weight)
		launch1D(d, "causal_conv1d_bwd_dw_kernel", c.C*c.K, x, c.Weight.W, dy, g, intconv.To[int32](T), intconv.To[int32](c.C), intconv.To[int32](c.K), c.actArg())
		d.MarkWritten(g)
	}
	return []*tensor.T{dx}
}

func (g *GatedDeltaRule) SupportsDevice() bool { return g.D == 64 || g.D == 128 }

func (g *GatedDeltaRule) kernel(dir string) string {
	return fmt.Sprintf("delta_rule_%s_d%d_kernel", dir, g.D)
}

// DeltaWideDev is implemented by devices with the two-threads-per-column D = 128 delta-rule kernels (delta_rule_{fwd,bwd}_wave_d128_kernel, block 256).
type DeltaWideDev interface{ DeltaWide128() bool }

// launchShape returns the kernel name and block size for the direction ("fwd" or "bwd") on this device.
func (g *GatedDeltaRule) launchShape(d Dev, dir string) (string, int) {
	if w, ok := d.(DeltaWideDev); ok && g.D == 128 && w.DeltaWide128() {
		return fmt.Sprintf("delta_rule_%s_wave_d128_kernel", dir), 256
	}
	return g.kernel(dir), g.D
}

func (g *GatedDeltaRule) ForwardDev(d Dev, in []*tensor.T) (*tensor.T, any) {
	q, k, v, br, ar := in[0], in[1], in[2], in[3], in[4]
	T := q.Rows()
	every := g.every()
	nck := (T + every - 1) / every
	o := d.Alloc(T, g.NV*g.D)
	ckpt := d.Alloc(g.NV * nck * g.D * g.D)
	fname, fblock := g.launchShape(d, "fwd")
	must(d.Launch(fname, [3]int{g.NV, 1, 1}, [3]int{fblock, 1, 1}, q, k, v, br, ar, g.A.W, g.DtBias.W, o, ckpt,
		intconv.To[int32](T), intconv.To[int32](g.NV), intconv.To[int32](g.NK), intconv.To[int32](every)))
	return o, tensorRelease{ckpt}
}

func (g *GatedDeltaRule) BackwardDev(d Dev, bc *BackCtx, dO *tensor.T) []*tensor.T {
	q, k, v, br, ar := bc.In[0], bc.In[1], bc.In[2], bc.In[3], bc.In[4]
	ckpt := bc.Saved.(tensorRelease)[0]
	T := q.Rows()
	every := g.every()
	scratch := d.Alloc(g.NV * (every + 1) * g.D * g.D)
	dqh, dkh := d.Alloc(g.NV*T*g.D), d.Alloc(g.NV*T*g.D)
	dv := d.Alloc(T, g.NV*g.D)
	dbr, dar := d.Alloc(T, g.NV), d.Alloc(T, g.NV)
	dA, dDt := d.Alloc(g.NV), d.Alloc(g.NV)
	bname, bblock := g.launchShape(d, "bwd")
	must(d.Launch(bname, [3]int{g.NV, 1, 1}, [3]int{bblock, 1, 1}, q, k, v, br, ar, g.A.W, g.DtBias.W, dO, ckpt,
		scratch, dqh, dkh, dv, dbr, dar, dA, dDt, intconv.To[int32](T), intconv.To[int32](g.NV), intconv.To[int32](g.NK), intconv.To[int32](every)))
	dq, dk := d.Alloc(T, g.NK*g.D), d.Alloc(T, g.NK*g.D)
	launch1D(d, "delta_rule_reduce_heads_kernel", dq.Size(), dqh, dkh, dq, dk, intconv.To[int32](T), intconv.To[int32](g.NV), intconv.To[int32](g.NK), intconv.To[int32](g.D))
	if g.A.Trainable {
		ga := gradDev(g.A)
		launch1D(d, "add_scaled_kernel", g.NV, ga, dA, ga, intconv.To[int32](g.NV), float32(1))
		d.MarkWritten(ga)
	}
	if g.DtBias.Trainable {
		gd := gradDev(g.DtBias)
		launch1D(d, "add_scaled_kernel", g.NV, gd, dDt, gd, intconv.To[int32](g.NV), float32(1))
		d.MarkWritten(gd)
	}
	for _, t := range []*tensor.T{scratch, dqh, dkh, dA, dDt} {
		t.Free()
	}
	return []*tensor.T{dq, dk, dv, dbr, dar}
}

var _ = math.Pi

// ReleaseDevice frees the cached device copy of the sign vector.
func (h *Hadamard) ReleaseDevice() {
	if h.signsT != nil {
		h.signsT.Transient = true
		h.signsT.Free()
		h.signsT = nil
	}
}

// HadamardWaveDev is implemented by devices with the wave-per-segment Walsh-Hadamard kernel (hadamard_train_wave_kernel, block sizes >= 32).
type HadamardWaveDev interface{ HadamardWave() bool }
