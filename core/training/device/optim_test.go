package device_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/fit"
	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/optim"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/core/training/weights"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
)

// params builds identical parameter sets with gradients for the host and the device.
func optParams(seed int64) []*ops.Param {
	rng := rand.New(rand.NewSource(seed))
	var ps []*ops.Param
	for i, n := range []int{5000, 37, 2048} {
		p := &ops.Param{Name: "p", W: gradcheck.Randn(rng, 1, n), Trainable: true}
		p.G = gradcheck.Randn(rng, 3, n)
		_ = i
		ps = append(ps, p)
	}
	return ps
}

func TestDeviceAdamWMatchesHost(t *testing.T) {
	s := session(t)
	for _, c := range []struct {
		name string
		wd   float64
		clip float64
	}{{"plain", 0, 0}, {"weight_decay_clip", 0.1, 1}} {
		t.Run(c.name, func(t *testing.T) {
			host, dev := optParams(1), optParams(1)
			ho := optim.NewAdamW(c.wd)
			do := s.NewOptimizer(c.wd)
			for step := 0; step < 12; step++ {
				// fresh gradients each step, identical on both sides
				rng := rand.New(rand.NewSource(int64(100 + step)))
				for i := range host {
					g := gradcheck.Randn(rng, 3, host[i].W.Size())
					host[i].G = g.Clone()
					dev[i].G = g.Clone()
				}
				hn := ho.ScaleClip(host, 0.5, c.clip)
				dn := do.ScaleClip(dev, 0.5, c.clip)
				if math.Abs(hn-dn) > 1e-4*math.Max(1, hn) {
					t.Fatalf("step %d: gradient norm host %.6f device %.6f", step, hn, dn)
				}
				ho.Step(host, 1e-2)
				do.Step(dev, 1e-2)
			}
			for i := range host {
				if e := torchtest.RelRMS(dev[i].W.Host(), host[i].W.Data); e > 1e-5 {
					t.Fatalf("param %d differs after 12 steps: rel-RMS %.2e", i, e)
				}
			}

			// snapshot / restore round trip
			snap := do.Snapshot()
			before := append([]float32(nil), dev[0].W.Host()...)
			do.Step(dev, 1e-2)
			do.Restore(snap)
			for i := range dev {
				dev[i].W.Zero()
				copy(dev[i].W.Host(), host[i].W.Data) // weights are rolled back by the adapter, not the optimizer
				dev[i].W.Touch()
			}
			_ = before
			do.Step(dev, 1e-2)
			ho.Step(host, 1e-2)
			for i := range host {
				if e := torchtest.RelRMS(dev[i].W.Host(), host[i].W.Data); e > 1e-5 {
					t.Fatalf("after restore, param %d differs: rel-RMS %.2e", i, e)
				}
			}
		})
	}
}

// TestFullDeviceTrainingTracksHost trains the same adapter with host execution and
// with device execution plus the device optimizer; the losses must follow each other.
func TestFullDeviceTrainingTracksHost(t *testing.T) {
	s := session(t)
	_, _, image := weightstest.Fixture(t, weightstest.Quants[0], 3)
	run := func(device bool) []float64 {
		r, _ := gguf.ParseBytes(image)
		g := weights.FromReader(r)
		spec, _ := g.Spec()
		var w arch.Weights = g
		if device {
			w = s.Provider(g)
		}
		m, err := arch.Build(spec, w)
		if err != nil {
			t.Fatal(err)
		}
		if device {
			m.Device = s
		}
		ad, _ := lora.Apply(m, lora.Config{Rank: 4, Alpha: 8, Targets: []string{"all"}, Seed: 1})
		ds := examples(spec.Vocab)
		tr := fit.New(m, ad.Params(), fit.Config{Schedule: optim.Constant(1e-2), BatchExamples: 3, Epochs: 1, ClipNorm: 1, Checkpoint: device})
		if device {
			if _, ok := tr.Opt.(interface {
				ScaleClip([]*ops.Param, float32, float64) float64
			}); !ok {
				t.Fatal("optimizer interface missing")
			}
		}
		var losses []float64
		for i := 0; i < 20; i++ {
			res, err := tr.Fit(t.Context(), ds)
			if err != nil {
				t.Fatal(err)
			}
			losses = append(losses, res.LastLoss)
		}
		return losses
	}
	host, dev := run(false), run(true)
	t.Logf("host   %.4f ... %.4f", host[0], host[len(host)-1])
	t.Logf("device %.4f ... %.4f", dev[0], dev[len(dev)-1])
	for i := range host {
		if d := math.Abs(host[i] - dev[i]); d > stepTol*math.Max(1, host[i]) {
			t.Fatalf("step %d: host %.5f vs device %.5f", i, host[i], dev[i])
		}
	}
	if dev[len(dev)-1] > dev[0]*0.7 {
		t.Fatalf("device training did not reduce the loss: %v", dev)
	}
	_ = gpuer.PLATFORM_AUTO
	_ = tensor.New
}
