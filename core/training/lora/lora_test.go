package lora

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_layerOf(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want int
	}{
		{"first layer", "blk.0.attn_q.weight", 0},
		{"two digits", "blk.12.ffn_up.weight", 12},
		{"outside a layer", "output.weight", -1},
		{"not at the start", "x.blk.3.attn_q", -1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, layerOf(c.in))
		})
	}
}

func TestConfig_matches(t *testing.T) {
	cases := []struct {
		name string
		cfg  Config
		in   string
		want bool
	}{
		{"substring target", Config{Targets: []string{"attn_v"}}, "blk.1.attn_v.weight", true},
		{"other target", Config{Targets: []string{"attn_v"}}, "blk.1.attn_q.weight", false},
		{"all selects every projection", Config{Targets: []string{"all"}}, "blk.1.ffn_up.weight", true},
		{"below the minimum layer", Config{Targets: []string{"all"}, MinLayer: 2}, "blk.1.attn_q.weight", false},
		{"at the minimum layer", Config{Targets: []string{"all"}, MinLayer: 1}, "blk.1.attn_q.weight", true},
		{"outside a layer is below any minimum", Config{Targets: []string{"all"}, MinLayer: 0}, "output.weight", false},
		{"no targets", Config{}, "blk.0.attn_q.weight", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, c.cfg.matches(c.in))
		})
	}
}

func TestConfig_scale(t *testing.T) {
	t.Run("alpha over rank", func(t *testing.T) {
		assert.Equal(t, float32(2), Config{Rank: 4, Alpha: 8}.scale())
	})
	t.Run("zero alpha is one", func(t *testing.T) {
		assert.Equal(t, float32(1), Config{Rank: 4}.scale())
	})
}

func TestApply(t *testing.T) {
	t.Run("attaches a no-op adapter to every match", func(t *testing.T) {
		m := toyModel(3)
		ad, err := Apply(m, Config{Rank: 2, Alpha: 4, Targets: []string{"attn_q"}, MinLayer: 1, Seed: 7})
		require.NoError(t, err)
		require.Len(t, ad.Pairs, 2)
		assert.Equal(t, "blk.1.attn_q.weight", ad.Pairs[0].Target)
		assert.Equal(t, "blk.2.attn_q.weight", ad.Pairs[1].Target)
		for _, l := range m.Linears {
			if l.Name == "blk.1.attn_q.weight" || l.Name == "blk.2.attn_q.weight" {
				continue
			}
			assert.Nil(t, l.LoRA, l.Name)
		}
		lo := ad.Pairs[0].Layer
		assert.Same(t, lo, m.Linears[2].LoRA)
		assert.Equal(t, "blk.1.attn_q.lora_A", lo.A.Name)
		assert.Equal(t, "blk.1.attn_q.lora_B", lo.B.Name)
		assert.Equal(t, []int{2, TOY_IN}, lo.A.W.Shape)
		assert.Equal(t, []int{TOY_OUT, 2}, lo.B.W.Shape)
		assert.Equal(t, float32(2), lo.Scale)
		assert.True(t, lo.Enabled)
		assert.True(t, lo.A.Trainable)
		assert.True(t, lo.B.Trainable)
		assert.Equal(t, make([]float32, TOY_OUT*2), lo.B.W.Data, "B starts at zero")
		for _, a := range lo.A.W.Data {
			assert.LessOrEqual(t, a*a, float32(1)/TOY_IN, "A within the kaiming bound")
		}
		assert.NotEqual(t, make([]float32, 2*TOY_IN), lo.A.W.Data)
	})
	t.Run("the seed makes it reproducible", func(t *testing.T) {
		cfg := Config{Rank: 1, Targets: []string{"all"}, Seed: 3}
		a, err := Apply(toyModel(1), cfg)
		require.NoError(t, err)
		b, err := Apply(toyModel(1), cfg)
		require.NoError(t, err)
		assert.Equal(t, a.Snapshot(), b.Snapshot())
	})
	cases := []struct {
		name string
		cfg  Config
		want string
	}{
		{"zero rank", Config{Rank: 0, Targets: []string{"all"}}, "rank must be positive"},
		{"no targets", Config{Rank: 1}, "no targets given"},
		{"no match", Config{Rank: 1, Targets: []string{"ffn_gate"}}, "matched no projection"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ad, err := Apply(toyModel(1), c.cfg)
			require.Error(t, err)
			assert.Contains(t, err.Error(), c.want)
			assert.Nil(t, ad)
		})
	}
}

func TestAdapter_Params(t *testing.T) {
	t.Run("A and B of every pair in order", func(t *testing.T) {
		_, ad := trained(t)
		ps := ad.Params()
		require.Len(t, ps, 4)
		assert.Equal(t, []string{"blk.0.attn_q.lora_A", "blk.0.attn_q.lora_B", "blk.1.attn_q.lora_A", "blk.1.attn_q.lora_B"},
			[]string{ps[0].Name, ps[1].Name, ps[2].Name, ps[3].Name})
	})
	t.Run("empty adapter", func(t *testing.T) {
		assert.Empty(t, (&Adapter{}).Params())
	})
}

func TestAdapter_NumParams(t *testing.T) {
	t.Run("sum of every adapter scalar", func(t *testing.T) {
		_, ad := trained(t)
		assert.Equal(t, 2*(2*TOY_IN+TOY_OUT*2), ad.NumParams())
	})
}

func TestAdapter_SetEnabled(t *testing.T) {
	t.Run("switches every pair", func(t *testing.T) {
		_, ad := trained(t)
		ad.SetEnabled(false)
		for _, p := range ad.Pairs {
			assert.False(t, p.Layer.Enabled)
		}
		ad.SetEnabled(true)
		for _, p := range ad.Pairs {
			assert.True(t, p.Layer.Enabled)
		}
	})
}

func TestAdapter_Freeze(t *testing.T) {
	t.Run("toggles trainable", func(t *testing.T) {
		_, ad := trained(t)
		ad.Freeze(true)
		for _, p := range ad.Params() {
			assert.False(t, p.Trainable)
		}
		ad.Freeze(false)
		for _, p := range ad.Params() {
			assert.True(t, p.Trainable)
		}
	})
}

func TestAdapter_Snapshot(t *testing.T) {
	t.Run("deep copy of every weight", func(t *testing.T) {
		_, ad := trained(t)
		s := ad.Snapshot()
		require.Len(t, s, 4)
		assert.Equal(t, ad.Params()[1].W.Data, s[1])
		ad.Params()[1].W.Data[0] = -1
		assert.NotEqual(t, float32(-1), s[1][0])
	})
}

func TestAdapter_Restore(t *testing.T) {
	t.Run("rolls the weights back and touches them", func(t *testing.T) {
		_, ad := trained(t)
		s := ad.Snapshot()
		p := ad.Params()[0]
		p.W.Dev = struct{}{}
		p.W.Data[0] = -1
		require.NoError(t, ad.Restore(s))
		assert.Equal(t, s[0], p.W.Data)
		assert.True(t, p.W.DevStale)
	})
	t.Run("wrong tensor count", func(t *testing.T) {
		_, ad := trained(t)
		err := ad.Restore(Snapshot{{1}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "snapshot has 1 tensors, adapter has 4")
	})
}

func TestAdapter_Detach(t *testing.T) {
	t.Run("removes every adapter from the model", func(t *testing.T) {
		m, ad := trained(t)
		ad.Detach(m)
		for _, l := range m.Linears {
			assert.Nil(t, l.LoRA, l.Name)
		}
	})
}
