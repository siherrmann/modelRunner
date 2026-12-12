package device_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/device"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/core/training/weights"
)

// encodeQ4_1 quantises rows of `in` floats (in % 32 == 0) into ggml block_q4_1 (fp16 d, fp16 m, 16 nibble bytes: w = d*q + m) and returns the
// bytes together with what they decode to.
func encodeQ4_1(w []float32, in int) ([]byte, []float32) {
	var raw []byte
	dec := make([]float32, len(w))
	for b := 0; b < len(w)/32; b++ {
		blk := w[b*32 : (b+1)*32]
		mn, mx := blk[0], blk[0]
		for _, v := range blk {
			mn, mx = min(mn, v), max(mx, v)
		}
		d := (mx - mn) / 15
		dh, mh := f16(d), f16(mn)
		d, mn = f16back(dh), f16back(mh)
		raw = append(raw, byte(dh), byte(dh>>8), byte(mh), byte(mh>>8))
		qs := make([]byte, 16)
		for j, v := range blk {
			q := 0
			if d > 0 {
				q = int(math.Round(float64((v - mn) / d)))
			}
			q = max(0, min(15, q))
			if j < 16 {
				qs[j] |= byte(q)
			} else {
				qs[j-16] |= byte(q) << 4
			}
			dec[b*32+j] = float32(q)*d + mn
		}
		raw = append(raw, qs...)
	}
	return raw, dec
}

func f16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int((b>>23)&0xff) - 127 + 15
	mant := b & 0x7fffff
	switch {
	case exp <= 0:
		return sign
	case exp >= 31:
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func f16back(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		return float32(math.Ldexp(float64(mant), -24)) * float32(1-2*int(sign>>31))
	case 31:
		return float32(math.Inf(1))
	}
	return math.Float32frombits(sign | uint32(exp-15+127)<<23 | mant<<13)
}

// fakeStacks hands out stacked Q4_1 expert tensors (as a GGUF would) and the matching decoded dense matrices.
type fakeStacks struct {
	arch.Weights
	raw map[string][]byte
	dec map[string][][]float32
	n   int
}

func (f *fakeStacks) ExpertStack(name string, n, out, in int) (*weights.ExpertStack, error) {
	r := f.raw[name]
	return &weights.ExpertStack{Raw: r, Type: 3, N: n, Out: out, In: in, BytesPerExp: len(r) / n}, nil
}

func buildStacks(rng *rand.Rand, names []string, n, out, in int) *fakeStacks {
	f := &fakeStacks{raw: map[string][]byte{}, dec: map[string][][]float32{}, n: n}
	for _, name := range names {
		var all []byte
		for e := 0; e < n; e++ {
			w := make([]float32, out*in)
			for i := range w {
				w[i] = float32(rng.NormFloat64() * 0.5)
			}
			raw, dec := encodeQ4_1(w, in)
			all = append(all, raw...)
			f.dec[name] = append(f.dec[name], dec)
		}
		f.raw[name] = all
	}
	return f
}

// The device MoE (Q4_1 expert stacks streamed to the device, routing on the host, gather / expert GEMMs / scatter on the device) must equal
// the host MoE over the decoded weights, forward and the gradient with respect to the input.
func TestDevMoEMatchesHost(t *testing.T) {
	devMoEMatchesHost(t, 64, 32, 32, 41, 8, 2) // loop path (width not a multiple of 64)
}

// the grouped kernels (training_moe): hidden and inter multiples of 64, ragged tiles (T not a multiple of anything), experts with 0 rows
func TestDevMoEGroupedMatchesHost(t *testing.T) {
	for _, c := range [][4]int{{128, 64, 64, 301}, {128, 64, 64, 700}, {256, 128, 64, 100}, {256, 128, 64, 700}} {
		t.Logf("case h=%d it=%d T=%d", c[0], c[1], c[3])
		devMoEMatchesHost(t, c[0], c[1], c[2], c[3], 8, 2)
	}
}

func devMoEMatchesHost(t *testing.T, h, it, sit, T, ne, k int) {
	s := session(t)
	rng := rand.New(rand.NewSource(5))
	hostW := func(rows, cols int, std float64) *ops.Dense {
		return ops.NewDense(&ops.Param{Name: "w", W: gradcheck.Randn(rng, std, rows, cols)})
	}
	router := hostW(ne, h, 1.5)
	roundBF16(router.P.W.Data) // router and input are bf16-exact: the device router GEMM then picks the same experts as the host (no flips of near-tied top-k choices)
	shG, shU, shD := hostW(sit, h, 0.5), hostW(sit, h, 0.5), hostW(h, sit, 0.5)
	gS := buildStacks(rng, []string{"g"}, ne, it, h)
	uS := buildStacks(rng, []string{"uu"}, ne, it, h)
	dS := buildStacks(rng, []string{"ddd"}, ne, h, it)

	// host MoE over the decoded dense matrices
	host := &ops.MoE{Name: "moe", Hidden: h, NExperts: ne, TopK: k, Inter: it, Sigmoid: true, Renorm: true, Scale: 1, Router: router,
		SharedGate: shG, SharedUp: shU, SharedDown: shD}
	for e := 0; e < ne; e++ {
		host.Gate = append(host.Gate, denseOf(gS.dec["g"][e], it, h))
		host.Up = append(host.Up, denseOf(uS.dec["uu"][e], it, h))
		host.Down = append(host.Down, denseOf(dS.dec["ddd"][e], h, it))
	}
	// device MoE: the same router/shared weights uploaded, experts as streamed Q4_1 stacks
	all := &multiStacks{Weights: &arch.Random{Seed: 1}, parts: []*fakeStacks{gS, uS, dS}}
	prov := s.Provider(all)
	dev := &ops.MoE{Name: "moe", Hidden: h, NExperts: ne, TopK: k, Inter: it, Sigmoid: true, Renorm: true, Scale: 1}
	var err error
	dev.Router = uploadDense(t, s, router)
	dev.SharedGate, dev.SharedUp, dev.SharedDown = uploadDense(t, s, shG), uploadDense(t, s, shU), uploadDense(t, s, shD)
	ew := prov.(arch.ExpertWeights)
	if dev.Gate, err = ew.Experts("g", ne, it, h); err != nil {
		t.Fatal(err)
	}
	if dev.Up, err = ew.Experts("uu", ne, it, h); err != nil {
		t.Fatal(err)
	}
	if dev.Down, err = ew.Experts("ddd", ne, h, it); err != nil {
		t.Fatal(err)
	}

	x := gradcheck.Randn(rng, 1, T, h)
	roundBF16(x.Data)
	dy := gradcheck.Randn(rng, 1, T, h)
	hout, hsaved := host.Forward([]*tensor.T{x.Clone()})
	hg := host.Backward(&ops.BackCtx{In: []*tensor.T{x.Clone()}, Out: hout, Saved: hsaved, NeedIn: []bool{true}}, dy.Clone())

	base := s.LiveBuffers()
	xd := x.Clone()
	xd.Transient = true
	dyd := dy.Clone()
	dyd.Transient = true
	dout, dsaved := dev.ForwardDev(s, []*tensor.T{xd})
	gOut := append([]float32(nil), dout.Host()...)
	if e := torchtest.RelRMS(dout.Host(), hout.Data); e > 4e-2 {
		t.Errorf("forward rel-RMS %.2e", e)
	}
	dg := dev.BackwardDev(s, &ops.BackCtx{In: []*tensor.T{xd}, Out: dout, Saved: dsaved, NeedIn: []bool{true}}, dyd)
	if e := torchtest.RelRMS(dg[0].Host(), hg[0].Data); e > 6e-2 {
		t.Errorf("dx rel-RMS %.2e", e)
	}
	gDx := append([]float32(nil), dg[0].Host()...)
	t.Logf("stack uploads %d (3 stacks)", s.StackUploads())
	if rel, ok := dsaved.(ops.Releaser); ok {
		rel.Release()
	}
	for _, tt := range []*tensor.T{dout, dyd, xd, dg[0]} {
		tt.Free()
	}
	if live := s.LiveBuffers(); live != base {
		t.Errorf("%d device buffers leaked", live-base)
	}
	if h > 64 { // grouped kernels == per-expert loop (same bf16 operands and routing logits; only the summation order differs)
		defer ops.SetMoELoopForTest(true)()
		xl, dl := x.Clone(), dy.Clone()
		xl.Transient, dl.Transient = true, true
		lOut, lSaved := dev.ForwardDev(s, []*tensor.T{xl})
		lDx := dev.BackwardDev(s, &ops.BackCtx{In: []*tensor.T{xl}, Out: lOut, Saved: lSaved, NeedIn: []bool{true}}, dl)
		if e := torchtest.RelRMS(gOut, lOut.Host()); e > 3e-3 {
			t.Errorf("grouped vs loop forward rel-RMS %.2e", e)
		}
		if e := torchtest.RelRMS(gDx, lDx[0].Host()); e > 3e-3 {
			t.Errorf("grouped vs loop dx rel-RMS %.2e", e)
		}
	}
}

func denseOf(w []float32, out, in int) *ops.Dense {
	return ops.NewDense(&ops.Param{Name: "w", W: tensor.FromData(append([]float32(nil), w...), out, in)})
}

func uploadDense(t testing.TB, s *device.Session, d *ops.Dense) ops.Weight {
	t.Helper()
	dw, err := s.UploadDense(d)
	if err != nil {
		t.Fatal(err)
	}
	return dw
}

// multiStacks routes ExpertStack lookups to several fakeStacks.
type multiStacks struct {
	arch.Weights
	parts []*fakeStacks
}

func (m *multiStacks) ExpertStack(name string, n, out, in int) (*weights.ExpertStack, error) {
	for _, p := range m.parts {
		if _, ok := p.raw[name]; ok {
			return p.ExpertStack(name, n, out, in)
		}
	}
	return nil, nil
}

// many experts and top-6, like Flint (256 experts: tiles of experts with 0..few rows, expert ids above 8)
func TestDevMoEGroupedManyExperts(t *testing.T) {
	devMoEMatchesHost(t, 128, 64, 64, 200, 64, 6)
	devMoEMatchesHost(t, 128, 64, 64, 300, 256, 6)
}

// roundBF16 rounds every value to the nearest bfloat16 (ties to even), in place.
func roundBF16(v []float32) {
	for i, f := range v {
		u := math.Float32bits(f)
		u += 0x7fff + (u>>16)&1
		v[i] = math.Float32frombits(u &^ 0xffff)
	}
}

// the routing kernels against the host routing: expert ids, weights, per-expert ascending pair lists, tile list
func TestMoERouteKernels(t *testing.T) {
	s := session(t)
	rng := rand.New(rand.NewSource(3))
	for _, c := range [][3]int{{40, 8, 2}, {300, 8, 2}, {700, 64, 6}, {1500, 256, 6}} {
		T, ne, k := c[0], c[1], c[2]
		m := &ops.MoE{NExperts: ne, TopK: k, Sigmoid: true, Renorm: true, Scale: 1.5}
		lg := gradcheck.Randn(rng, 2, T, ne)
		r := m.Routes(lg.Data, T)
		lt := lg.Clone()
		lt.Transient = true
		ids, wts, counts, pairs := s.Alloc(T*k), s.Alloc(T*k), s.Alloc(ne), s.Alloc(ne*T)
		maxTiles := (T*k+127)/128 + ne
		tiles, nt := s.Alloc(2*maxTiles), s.Alloc(1)
		blk := [3]int{256, 1, 1}
		must := func(err error) {
			if err != nil {
				t.Fatal(err)
			}
		}
		must(s.Launch("moe_topk_kernel", [3]int{(T + 127) / 128, 1, 1}, [3]int{128, 1, 1}, lt, ids, wts, int32(T), int32(ne), int32(k), int32(1), float32(1.5)))
		must(s.Launch("moe_bucket_kernel", [3]int{ne, 1, 1}, blk, ids, counts, pairs, int32(T), int32(T*k)))
		must(s.Launch("moe_tiles_kernel", [3]int{1, 1, 1}, blk, counts, tiles, nt, int32(ne)))
		for _, x := range []*tensor.T{ids, wts, counts, pairs, tiles, nt} {
			s.MarkWritten(x)
		}
		gi, gw, gc, gp, gt, gn := ids.Host(), wts.Host(), counts.Host(), pairs.Host(), tiles.Host(), nt.Host()
		ib := func(v float32) int { return int(math.Float32bits(v)) }
		bad := 0
		for p := 0; p < T*k; p++ {
			if ib(gi[p]) != r.Expert[p] || math.Abs(float64(gw[p]-r.Weight[p])) > 1e-5 {
				bad++
			}
		}
		badP, nTiles := 0, 0
		for e := 0; e < ne; e++ {
			if ib(gc[e]) != len(r.PerExp[e]) {
				badP++
				continue
			}
			for i, p := range r.PerExp[e] {
				if ib(gp[e*T+i]) != p {
					badP++
				}
			}
			nTiles += (len(r.PerExp[e]) + 127) / 128
		}
		if bad != 0 || badP != 0 || ib(gn[0]) != nTiles {
			t.Errorf("T=%d ne=%d: %d wrong ids/weights, %d wrong pair lists, tiles %d want %d", T, ne, bad, badP, ib(gn[0]), nTiles)
		}
		_ = gt
	}
}
