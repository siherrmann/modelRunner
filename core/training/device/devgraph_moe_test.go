package device_test

import (
	"fmt"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/device"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/weights"
)

// qRandom is a random provider whose experts are Q4_1 stacks: the device model streams the stacks (grouped MoE kernels), the host model gets the
// decoded dense matrices, so both compute with the same weights.
type qRandom struct{ *arch.Random }

func (q qRandom) quant(name string, n, out, in int) ([]byte, [][]float32) {
	var all []byte
	var dec [][]float32
	for e := 0; e < n; e++ {
		w, err := q.Random.Matrix(fmt.Sprintf("%s#%d", name, e), out, in)
		if err != nil {
			panic(err)
		}
		raw, dq := encodeQ4_1(w.(*ops.Dense).P.W.Data, in)
		all, dec = append(all, raw...), append(dec, dq)
	}
	return all, dec
}

func (q qRandom) Experts(name string, n, out, in int) ([]ops.Weight, error) {
	_, dec := q.quant(name, n, out, in)
	ws := make([]ops.Weight, n)
	for e := range ws {
		ws[e] = denseOf(dec[e], out, in)
	}
	return ws, nil
}

func (q qRandom) ExpertStack(name string, n, out, in int) (*weights.ExpertStack, error) {
	raw, _ := q.quant(name, n, out, in)
	return &weights.ExpertStack{Raw: raw, Type: 3, N: n, Out: out, In: in, BytesPerExp: len(raw) / n}, nil
}

func flintLikeSpec() arch.Spec {
	s := tinySpec("flintlike")
	s.Layers = 4
	s.QKNorm = true
	s.MoE = &arch.MoESpec{NExperts: 8, TopK: 2, Inter: 64, SharedInter: 64, Sigmoid: true, Renorm: true, Scale: 1}
	s.PerLayer = []arch.LayerSpec{{NoRoPE: true}, {MoE: true, Window: 6}, {MoE: true, NoRoPE: true}, {MoE: true, Window: 6}}
	return s
}

// A whole graph with grouped-MoE layers: the device run (grouped kernels, saved state released and rebuilt under checkpointing, expert upload /
// prefetch) equals the host run in loss and every adapter gradient, and a second step leaks no device buffers.
func TestDeviceGraphGroupedMoEMatchesHost(t *testing.T) {
	s := session(t)
	spec := flintLikeSpec()
	build := func(sess *device.Session) (*arch.Model, *lora.Adapter) {
		var w arch.Weights = qRandom{&arch.Random{Seed: 23, Std: 0.3, Noise: 0.1}}
		if sess != nil {
			w = sess.Provider(w)
		}
		m, err := arch.Build(spec, w)
		if err != nil {
			t.Fatal(err)
		}
		ad, err := lora.Apply(m, lora.Config{Rank: 4, Alpha: 8, Targets: []string{"attn"}, Seed: 5})
		if err != nil {
			t.Fatal(err)
		}
		for _, p := range ad.Pairs {
			for i := range p.Layer.B.W.Data {
				p.Layer.B.W.Data[i] = float32(i%7-3) * 0.01
			}
		}
		return m, ad
	}
	for _, ckpt := range []bool{false, true} {
		t.Run(map[bool]string{false: "stored", true: "checkpoint"}[ckpt], func(t *testing.T) {
			ex := example(spec.Vocab, 48)
			hm, had := build(nil)
			hl, hg := step(t, hm, had, ex, nil, ckpt)
			dm, dad := build(s)
			dm.Device = s
			dl, dg := step(t, dm, dad, ex, s, ckpt)
			base := s.LiveBuffers() // the first step uploads the frozen small weights
			dl, dg = step(t, dm, dad, ex, s, ckpt)
			if live := s.LiveBuffers(); live != base {
				t.Errorf("%d device buffers leaked by the second step", live-base)
			}
			if d := (dl - hl) / hl; d > 2*graphLossTol || d < -2*graphLossTol {
				t.Fatalf("loss: device %.6f vs host %.6f", dl, hl)
			}
			for i := range hg {
				if hg[i] == nil {
					continue
				}
				if e := torchtest.RelRMS(dg[i], hg[i]); e > 3*graphGradTol {
					t.Errorf("adapter gradient %d (%s): rel-RMS %.2e", i, dad.Params()[i].Name, e)
				}
			}
		})
	}
}
