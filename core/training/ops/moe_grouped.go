package ops

import (
	"strings"
	"sync/atomic"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Grouped device execution of MoE: the whole layer (routing, every expert's gate/up/down, the combine) runs as a handful of kernels over the
// raw Q4_1 expert stacks instead of a host loop over the experts (see gpuer platform/*/shaders/training_moe.*). It applies when the device offers
// MoEDev, the router is the sigmoid gate and the three expert lists are stacked tensors resident-on-demand on that device; everything else keeps
// the per-expert loop of moe_dev.go (which also serves devices without MoEDev).

// MoEDev is a Dev that can launch the grouped expert kernels: stacked-expert weights may appear among the buffer arguments (they resolve to the
// device address of the stack, uploading it if it is not resident).
type MoEDev interface {
	Dev
	LaunchMoE(kernel string, grid, block [3]int, args ...any) error
}

// StackedWeight is a Weight that is one expert of a stacked Q4_1 tensor on the device.
type StackedWeight interface {
	Weight
	// ExpertMatBytes is the encoded size of one expert matrix; IsExpertStack reports that the weight is a view into a stack.
	ExpertMatBytes() int64
	IsExpertStack() bool
}

type moeGrouped struct {
	ids, wts, counts, pairs, tiles, nTiles *tensor.T
	logits, hg, hu, y                      *tensor.T
	maxTiles                               int
}

func (g *moeGrouped) Release() {
	for _, t := range []*tensor.T{g.ids, g.wts, g.counts, g.pairs, g.tiles, g.nTiles, g.logits, g.hg, g.hu, g.y} {
		if t != nil {
			t.Free()
		}
	}
}

// groupedDev returns the device when the grouped path applies to this layer.
// moeKernelsMissing is set when the kernel module of the platform lacks the training_moe kernels (an older kernel blob): the loop path serves then.
var moeKernelsMissing atomic.Bool

// moeForceLoop is a test hook (grouped-vs-loop comparison); the loop stays a production path only for devices without MoEDev and non-grouped layers.
var moeForceLoop atomic.Bool

// SetMoELoopForTest forces the per-expert loop for the layers that would run grouped (tests only; returns a restore func).
func SetMoELoopForTest(on bool) (restore func()) {
	old := moeForceLoop.Swap(on)
	return func() { moeForceLoop.Store(old) }
}

func (m *MoE) groupedDev(d Dev) (MoEDev, int64, bool) {
	md, ok := d.(MoEDev)
	if !ok || moeKernelsMissing.Load() || moeForceLoop.Load() {
		return nil, 0, false
	}
	if !m.Sigmoid || m.TopK > 16 || m.NExperts > 512 || m.Hidden%64 != 0 || m.Inter%64 != 0 || len(m.Gate) != m.NExperts {
		return nil, 0, false
	}
	var mat int64
	for _, ws := range [][]Weight{m.Gate, m.Up, m.Down} {
		sw, ok := ws[0].(StackedWeight)
		if !ok || !sw.IsExpertStack() {
			return nil, 0, false
		}
		if mat != 0 && sw.ExpertMatBytes() != mat {
			return nil, 0, false
		}
		mat = sw.ExpertMatBytes()
	}
	return md, mat, true
}

func (m *MoE) forwardGrouped(d MoEDev, mat int64, x *tensor.T) (*tensor.T, *moeGrouped) {
	t, h, k, ne, in := x.Rows(), m.Hidden, m.TopK, m.NExperts, m.Inter
	p := t * k
	g := &moeGrouped{logits: mulTDev(d, m.Router, x, t), maxTiles: (p+127)/128 + ne}
	g.ids, g.wts = d.Alloc(p), d.Alloc(p)
	g.counts, g.pairs = d.Alloc(ne), d.Alloc(ne*t)
	g.tiles, g.nTiles = d.Alloc(2*g.maxTiles), d.Alloc(1)
	if err := d.Launch("moe_topk_kernel", [3]int{(t + 127) / 128, 1, 1}, [3]int{128, 1, 1}, g.logits, g.ids, g.wts, intconv.To[int32](t), intconv.To[int32](ne), intconv.To[int32](k), b2i(m.Renorm), m.scale()); err != nil {
		if strings.Contains(err.Error(), "not found") {
			moeKernelsMissing.Store(true)
			g.Release()
			return nil, nil
		}
		panic(err)
	}
	must(d.Launch("moe_bucket_kernel", [3]int{ne, 1, 1}, block256, g.ids, g.counts, g.pairs, intconv.To[int32](t), intconv.To[int32](p)))
	must(d.Launch("moe_tiles_kernel", [3]int{1, 1, 1}, block256, g.counts, g.tiles, g.nTiles, intconv.To[int32](ne)))
	g.hg, g.hu = d.Alloc(p, in), d.Alloc(p, in)
	act := d.Alloc(p, in)
	must(d.LaunchMoE("moe_gate_up_fwd_kernel", [3]int{(in + 63) / 64, g.maxTiles, 1}, block256,
		x, m.Gate[0], m.Up[0], g.counts, g.pairs, g.tiles, g.nTiles, g.hg, g.hu, act, intconv.To[int32](t), intconv.To[int32](k), intconv.To[int32](h), intconv.To[int32](in), intconv.To[uint64](mat)))
	g.y = d.Alloc(p, h)
	must(d.LaunchMoE("moe_down_fwd_kernel", [3]int{(h + 63) / 64, g.maxTiles, 1}, block256,
		act, m.Down[0], g.counts, g.pairs, g.tiles, g.nTiles, g.y, intconv.To[int32](t), intconv.To[int32](k), intconv.To[int32](h), intconv.To[int32](in), intconv.To[uint64](mat)))
	act.Free()
	shared := g.wts // placeholder when there is no shared expert (never read)
	var ys *tensor.T
	if m.SharedGate != nil {
		var hg, hu *tensor.T
		ys, hg, hu = expertFwdDev(d, m.SharedGate, m.SharedUp, m.SharedDown, x, t)
		hg.Free()
		hu.Free()
		shared = ys
	}
	out := d.Alloc(t, h)
	launch1D(d, "moe_combine_fwd_kernel", t*h, g.y, g.wts, shared, out, intconv.To[int32](t), intconv.To[int32](h), intconv.To[int32](k), b2i(ys != nil))
	if ys != nil {
		ys.Free()
	}
	d.MarkWritten(out)
	return out, g
}

func (m *MoE) backwardGrouped(d MoEDev, mat int64, g *moeGrouped, x, dOut *tensor.T) *tensor.T {
	t, h, k, ne, in := x.Rows(), m.Hidden, m.TopK, m.NExperts, m.Inter
	p := t * k
	dhg, dhu := d.Alloc(p, in), d.Alloc(p, in)
	must(d.LaunchMoE("moe_down_bwd_kernel", [3]int{(in + 63) / 64, g.maxTiles, 1}, block256,
		dOut, g.wts, m.Down[0], g.hg, g.hu, g.counts, g.pairs, g.tiles, g.nTiles, dhg, dhu, intconv.To[int32](t), intconv.To[int32](k), intconv.To[int32](h), intconv.To[int32](in), intconv.To[uint64](mat)))
	dxp := d.Alloc(p, h)
	must(d.LaunchMoE("moe_gate_up_bwd_kernel", [3]int{(h + 63) / 64, g.maxTiles, 1}, block256,
		dhg, dhu, m.Gate[0], m.Up[0], g.counts, g.pairs, g.tiles, g.nTiles, dxp, intconv.To[int32](t), intconv.To[int32](k), intconv.To[int32](h), intconv.To[int32](in), intconv.To[uint64](mat)))
	dhg.Free()
	dhu.Free()
	dx := d.Alloc(t, h)
	launch1D(d, "moe_dxsum_kernel", t*h, dxp, dx, intconv.To[int32](t), intconv.To[int32](h), intconv.To[int32](k), int32(0))
	dxp.Free()
	d.MarkWritten(dx)
	if m.SharedGate != nil {
		ys, hg, hu := expertFwdDev(d, m.SharedGate, m.SharedUp, m.SharedDown, x, t)
		ys.Free()
		dxs := expertBwdDev(d, m.SharedGate, m.SharedUp, m.SharedDown, dOut, hg, hu, t)
		must(d.AddInto(dx, dxs))
		dxs.Free()
		hg.Free()
		hu.Free()
	}
	if !m.RouterStopGrad {
		dw := d.Alloc(p)
		must(d.Launch("moe_dw_kernel", [3]int{p, 1, 1}, block256, dOut, g.y, dw, intconv.To[int32](h), intconv.To[int32](k)))
		dl := d.Alloc(t, ne)
		must(d.Launch("moe_dlogit_kernel", [3]int{t, 1, 1}, [3]int{64, 1, 1}, g.logits, g.ids, dw, dl, intconv.To[int32](t), intconv.To[int32](ne), intconv.To[int32](k), b2i(m.Renorm), m.scale()))
		dw.Free()
		dxr := mulBackDev(d, m.Router, dl, t)
		dl.Free()
		must(d.AddInto(dx, dxr))
		dxr.Free()
	}
	d.MarkWritten(dx)
	return dx
}

// backwardGroupedSaved runs the grouped backward with the forward's saved state, rebuilding it when there is none; nil when the kernels are missing.
func (m *MoE) backwardGroupedSaved(d MoEDev, mat int64, saved any, x, dOut *tensor.T) *tensor.T {
	g, _ := saved.(*moeGrouped)
	if g == nil {
		var o *tensor.T
		if o, g = m.forwardGrouped(d, mat, x); o == nil {
			return nil
		}
		o.Free()
		defer g.Release()
	}
	return m.backwardGrouped(d, mat, g, x, dOut)
}
