package device_test

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/device"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// BenchmarkProjection measures one realistic projection (2560 x 10240, 512
// tokens) forward and backward, CPU reference vs device, to show what the seam
// buys. Run with: go test -run xxx -bench Projection -benchtime 3x ./gpu
func BenchmarkProjection(b *testing.B) {
	const m, in, out = 512, 2560, 10240
	rng := rand.New(rand.NewSource(1))
	w := tensor.New(out, in)
	for i := range w.Data {
		w.Data[i] = float32(rng.NormFloat64() * 0.02)
	}
	p := &ops.Param{Name: "w", W: w}
	cpu := ops.NewDense(p)
	x, dy := randv(rng, m*in), randv(rng, m*out)

	s, err := device.NewSession(gpuer.PLATFORM_AUTO)
	if err != nil {
		b.Skipf("no device: %v", err)
	}
	defer s.Close()
	dev, err := s.Provider(denseProvider{cpu}).Matrix("w", out, in)
	if err != nil {
		b.Fatal(err)
	}
	y, dx := make([]float32, m*out), make([]float32, m*in)

	flops := float64(2 * m * in * out)
	for _, c := range []struct {
		name string
		w    ops.Weight
	}{{"cpu", cpu}, {"device-" + s.Name(), dev}} {
		b.Run(c.name+"/forward", func(b *testing.B) {
			b.SetBytes(int64(flops)) // reported "MB/s" is MFLOP/s
			for i := 0; i < b.N; i++ {
				c.w.MulT(x, m, y)
			}
		})
		b.Run(c.name+"/backward", func(b *testing.B) {
			b.SetBytes(int64(flops))
			for i := 0; i < b.N; i++ {
				c.w.MulBack(dy, m, dx)
			}
		})
	}
}

// denseProvider serves one frozen dense matrix to Session.Provider.
type denseProvider struct{ d *ops.Dense }

func (p denseProvider) Has(string) bool { return true }
func (p denseProvider) Matrix(string, int, int) (ops.Weight, error) {
	return p.d, nil
}
func (p denseProvider) Rows(string, int, int) (ops.RowSource, error) { return p.d, nil }
func (p denseProvider) Vector(string, int, float32) (*ops.Param, error) {
	return nil, nil
}

var _ arch.Weights = denseProvider{}

// randQ4_1Stack makes valid random Q4_1 bytes for n matrices of [out,in].
func randQ4_1Stack(rng *rand.Rand, n, out, in int) []byte {
	blocks := n * out * in / 32
	raw := make([]byte, blocks*20)
	dh, mh := f16(0.04), f16(-0.3)
	for b := 0; b < blocks; b++ {
		p := raw[b*20 : (b+1)*20]
		p[0], p[1], p[2], p[3] = byte(dh), byte(dh>>8), byte(mh), byte(mh>>8)
		rng.Read(p[4:])
	}
	return raw
}

// BenchmarkMoELayer times the forward and backward pass of one Flint-shaped MoE layer on the device: synthetic Q4_1
// stacks of the real shapes (256 experts top-6, H=2048, I=512, shared 1024) over 3000 tokens.
func BenchmarkMoELayer(b *testing.B) {
	b.ReportAllocs()
	s := session(b)
	rng := rand.New(rand.NewSource(5))
	const h, ne, k, it, sit, T = 2048, 256, 6, 512, 1024, 3000
	hostW := func(rows, cols int, std float64) *ops.Dense {
		return ops.NewDense(&ops.Param{Name: "w", W: gradcheck.Randn(rng, std, rows, cols)})
	}
	gS := &fakeStacks{raw: map[string][]byte{"g": randQ4_1Stack(rng, ne, it, h)}}
	uS := &fakeStacks{raw: map[string][]byte{"uu": randQ4_1Stack(rng, ne, it, h)}}
	dS := &fakeStacks{raw: map[string][]byte{"ddd": randQ4_1Stack(rng, ne, h, it)}}
	ew := s.Provider(&multiStacks{Weights: &arch.Random{Seed: 1}, parts: []*fakeStacks{gS, uS, dS}}).(arch.ExpertWeights)
	dev := &ops.MoE{Name: "moe", Hidden: h, NExperts: ne, TopK: k, Inter: it, Sigmoid: true, Renorm: true, Scale: 1}
	dev.Router = uploadDense(b, s, hostW(ne, h, 0.5))
	dev.SharedGate, dev.SharedUp = uploadDense(b, s, hostW(sit, h, 0.05)), uploadDense(b, s, hostW(sit, h, 0.05))
	dev.SharedDown = uploadDense(b, s, hostW(h, sit, 0.05))
	var err error
	if dev.Gate, err = ew.Experts("g", ne, it, h); err != nil {
		b.Fatal(err)
	}
	if dev.Up, err = ew.Experts("uu", ne, it, h); err != nil {
		b.Fatal(err)
	}
	if dev.Down, err = ew.Experts("ddd", ne, h, it); err != nil {
		b.Fatal(err)
	}
	x, dy := gradcheck.Randn(rng, 1, T, h), gradcheck.Randn(rng, 1, T, h)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		xd, dyd := x.Clone(), dy.Clone()
		xd.Transient, dyd.Transient = true, true
		out, saved := dev.ForwardDev(s, []*tensor.T{xd})
		dg := dev.BackwardDev(s, &ops.BackCtx{In: []*tensor.T{xd}, Out: out, Saved: saved, NeedIn: []bool{true}}, dyd)
		if err := s.Sync(); err != nil {
			b.Fatal(err)
		}
		for _, tt := range []*tensor.T{out, dyd, xd, dg[0]} {
			tt.Free()
		}
	}
}
