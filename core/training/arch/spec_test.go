package arch_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/stretchr/testify/assert"
)

func TestSpec_LayerAt(t *testing.T) {
	s := tiny("x")
	s.RotaryDim = 2
	full := arch.LayerSpec{Window: 3, RopeTheta: 5, RotaryDim: 6, HeadDim: 8, NHeads: 6, NKV: 3, FFN: 10}
	s.PerLayer = []arch.LayerSpec{full, {Window: 9}}
	t.Run("stated values stay", func(t *testing.T) {
		assert.Equal(t, full, s.LayerAt(0))
	})
	t.Run("absent values come from the model", func(t *testing.T) {
		assert.Equal(t, arch.LayerSpec{Window: 9, RopeTheta: 10000, RotaryDim: 2, HeadDim: 4, NHeads: 2, NKV: 1, FFN: 12}, s.LayerAt(1))
	})
	t.Run("a layer without an entry is a plain layer", func(t *testing.T) {
		assert.Equal(t, arch.LayerSpec{RopeTheta: 10000, RotaryDim: 2, HeadDim: 4, NHeads: 2, NKV: 1, FFN: 12}, s.LayerAt(2))
	})
}

func TestSpec_Validate(t *testing.T) {
	cases := []struct {
		name   string
		change func(s *arch.Spec)
		want   string
	}{
		{"accepts a complete spec", func(*arch.Spec) {}, ""},
		{"rejects an empty vocabulary", func(s *arch.Spec) { s.Vocab = 0 }, "vocab/hidden/layers must be positive"},
		{"rejects a model without KV heads", func(s *arch.Spec) { s.NKV = 0 }, "heads/kv heads/head dim must be positive"},
		{"rejects heads that do not group", func(s *arch.Spec) { s.NHeads, s.NKV = 4, 3 }, "4 heads not divisible by 3 kv heads"},
		{"rejects a missing FFN width", func(s *arch.Spec) { s.FFN = 0 }, "ffn width must be positive"},
		{"rejects per-layer values of another layer count", func(s *arch.Spec) { s.PerLayer = make([]arch.LayerSpec, 2) }, "PerLayer has 2 entries for 3 layers"},
		{"rejects a missing activation", func(s *arch.Spec) { s.Act = "" }, "Act is required"},
		{"rejects heads that do not group on one layer", func(s *arch.Spec) {
			s.PerLayer = []arch.LayerSpec{{}, {NHeads: 5, NKV: 2}, {}}
		}, "layer 1: 5 heads not divisible by 2 kv heads"},
		{"rejects a layer that shares its own KV", func(s *arch.Spec) {
			s.PerLayer = []arch.LayerSpec{{}, {ShareKV: true, ShareKVFrom: 1}, {}}
		}, "layer 1: ShareKVFrom 1 must be an earlier layer"},
		{"rejects a negative KV source", func(s *arch.Spec) {
			s.PerLayer = []arch.LayerSpec{{}, {ShareKV: true, ShareKVFrom: -1}, {}}
		}, "ShareKVFrom -1"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := tiny("x")
			c.change(&s)
			err := s.Validate()
			if c.want == "" {
				assert.NoError(t, err)
				return
			}
			assert.ErrorContains(t, err, c.want)
		})
	}
}
