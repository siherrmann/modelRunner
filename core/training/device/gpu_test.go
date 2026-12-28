package device_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/device"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/siherrmann/modelrunner/core/training/weights"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
)

func session(t testing.TB) *device.Session {
	t.Helper()
	s, err := device.NewSession(gpuer.PLATFORM_AUTO)
	if err != nil {
		t.Skipf("no gpuer device: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })
	if ks, ok := s.G.Engine.(backend.KernelSupport); ok && !ks.HasKernel("rmsnorm_fwd_kernel") {
		t.Skipf("the %s platform has no training kernels", s.Name())
	}
	t.Logf("device: %s", s.Name())
	return s
}

func randv(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return v
}

func relErr(a, b []float32) float64 {
	var num, den float64
	for i := range a {
		d := float64(a[i] - b[i])
		num += d * d
		den += float64(b[i]) * float64(b[i])
	}
	return math.Sqrt(num / (den + 1e-30))
}

// TestWeightMatchesCPU compares the device MulT/MulBack to the CPU reference
// for every storage type the fixtures can produce, including the chunked path.
func TestWeightMatchesCPU(t *testing.T) {
	s := session(t)
	for _, q := range weightstest.Quants {
		for _, chunk := range []int{0, 1024} { // 0 = default budget; 1024 forces several row chunks
			name := q.Name
			if chunk > 0 {
				name += "/chunked"
			}
			t.Run(name, func(t *testing.T) {
				if chunk > 0 {
					defer device.SetChunkElems(chunk)()
				}
				_, _, image := weightstest.Fixture(t, q, 3)
				r, _ := gguf.ParseBytes(image)
				g := weights.FromReader(r)
				prov := s.Provider(g)
				hid := q.Hidden
				for _, tc := range []struct {
					tensor  string
					out, in int
				}{
					{"blk.0.attn_q.weight", hid, hid},
					{"blk.1.ffn_up.weight", 2 * hid, hid},
					{"blk.1.ffn_down.weight", hid, 2 * hid},
				} {
					cpu, err := g.Matrix(tc.tensor, tc.out, tc.in)
					if err != nil {
						t.Fatal(err)
					}
					dev, err := prov.Matrix(tc.tensor, tc.out, tc.in)
					if err != nil {
						t.Fatal(err)
					}
					if _, onCPU := dev.(*weights.QWeight); onCPU {
						t.Fatalf("%s was not moved to the device", tc.tensor)
					}
					rng := rand.New(rand.NewSource(1))
					const m = 7
					x := randv(rng, m*tc.in)
					yc, yd := make([]float32, m*tc.out), make([]float32, m*tc.out)
					cpu.MulT(x, m, yc)
					dev.MulT(x, m, yd)
					if e := relErr(yd, yc); e > productTol {
						t.Fatalf("%s MulT rel err %.2e", tc.tensor, e)
					}
					dy := randv(rng, m*tc.out)
					dc, dd := make([]float32, m*tc.in), make([]float32, m*tc.in)
					cpu.MulBack(dy, m, dc)
					dev.MulBack(dy, m, dd)
					if e := relErr(dd, dc); e > productTol {
						t.Fatalf("%s MulBack rel err %.2e", tc.tensor, e)
					}
				}
			})
		}
	}
}

func examples(vocab int) []data.Example {
	rng := rand.New(rand.NewSource(4))
	out := make([]data.Example, 3)
	for i := range out {
		e := data.Example{Tokens: make([]int32, 8), Weights: make([]float32, 8)}
		for j := range e.Tokens {
			e.Tokens[j] = int32(rng.Intn(vocab))
			e.Weights[j] = 1
		}
		out[i] = e
	}
	return out
}

// TestTrainingOnDeviceMatchesCPU trains the same LoRA on the CPU and on the
// device and requires the losses to track each other.
func TestTrainingOnDeviceMatchesCPU(t *testing.T) {
	s := session(t)
	_, _, image := weightstest.Fixture(t, weightstest.Quants[0], 3)

	run := func(useGPU bool) []float64 {
		r, _ := gguf.ParseBytes(image)
		g := weights.FromReader(r)
		spec, _ := g.Spec()
		var w arch.Weights = g
		if useGPU {
			w = s.Provider(g)
		}
		m, err := arch.Build(spec, w)
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range m.Linears {
			if _, onDev := l.W.(*device.Weight); onDev != useGPU {
				t.Fatalf("%s: device placement %v, want %v", l.Name, onDev, useGPU)
			}
		}
		ad, _ := lora.Apply(m, lora.Config{Rank: 4, Alpha: 8, Targets: []string{"all"}, Seed: 1})
		ds := examples(spec.Vocab)
		tr := fit.New(m, ad.Params(), fit.Config{Schedule: optim.Constant(1e-2), BatchExamples: 3, Epochs: 1, ClipNorm: 1})
		var losses []float64
		for i := 0; i < 15; i++ {
			res, err := tr.Fit(t.Context(), ds)
			if err != nil {
				t.Fatal(err)
			}
			losses = append(losses, res.LastLoss)
		}
		return losses
	}
	cpu, dev := run(false), run(true)
	t.Logf("cpu    %.4f ... %.4f", cpu[0], cpu[len(cpu)-1])
	t.Logf("device %.4f ... %.4f", dev[0], dev[len(dev)-1])
	for i := range cpu {
		if d := math.Abs(cpu[i] - dev[i]); d > stepTol*math.Max(1, math.Abs(cpu[i])) {
			t.Fatalf("step %d: cpu %.5f vs device %.5f", i, cpu[i], dev[i])
		}
	}
	if dev[len(dev)-1] > dev[0]*0.8 {
		t.Fatalf("device training did not reduce the loss: %v", dev)
	}
}

// TestStreamedWeightMatchesCPU: a weight that does not fit on the device is kept
// on the host and streamed per call; the result must not change.
func TestStreamedWeightMatchesCPU(t *testing.T) {
	s := session(t)
	s.ForceStreaming(true)
	defer s.ForceStreaming(false)
	for _, q := range weightstest.Quants {
		t.Run(q.Name, func(t *testing.T) {
			_, _, image := weightstest.Fixture(t, q, 3)
			r, _ := gguf.ParseBytes(image)
			g := weights.FromReader(r)
			hid := q.Hidden
			cpu, _ := g.Matrix("blk.1.ffn_up.weight", 2*hid, hid)
			dev, err := s.Provider(g).Matrix("blk.1.ffn_up.weight", 2*hid, hid)
			if err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewSource(2))
			x := randv(rng, 5*hid)
			yc, yd := make([]float32, 5*2*hid), make([]float32, 5*2*hid)
			cpu.MulT(x, 5, yc)
			dev.MulT(x, 5, yd)
			if e := relErr(yd, yc); e > productTol {
				t.Fatalf("streamed MulT rel err %.2e", e)
			}
			dy := randv(rng, 5*2*hid)
			dc, dd := make([]float32, 5*hid), make([]float32, 5*hid)
			cpu.MulBack(dy, 5, dc)
			dev.MulBack(dy, 5, dd)
			if e := relErr(dd, dc); e > productTol {
				t.Fatalf("streamed MulBack rel err %.2e", e)
			}
			if _, streamed, n := s.Stats(); n == 0 {
				t.Fatalf("nothing was streamed (streamed MB=%d)", streamed)
			}
		})
	}
}
