package lora

import (
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAdapter_File(t *testing.T) {
	t.Run("rank, alpha, extra metadata and copied tensors", func(t *testing.T) {
		_, ad := trained(t)
		f := ad.File(Meta{"step": "7"})
		assert.Equal(t, "2", f.Meta["rank"])
		assert.Equal(t, "4", f.Meta["alpha"])
		assert.Equal(t, "7", f.Meta["step"])
		require.Len(t, f.Tensors, 4)
		a := f.Tensors["blk.1.attn_q.lora_A"]
		require.NotNil(t, a)
		assert.Equal(t, []int{2, TOY_IN}, a.Shape)
		assert.Equal(t, ad.Pairs[1].Layer.A.W.Data, a.Data)
		a.Data[0] = -1
		assert.NotEqual(t, float32(-1), ad.Pairs[1].Layer.A.W.Data[0], "the data is copied")
	})
	t.Run("zero alpha is stored as the rank", func(t *testing.T) {
		ad, err := Apply(toyModel(1), Config{Rank: 3, Targets: []string{"attn_v"}})
		require.NoError(t, err)
		assert.Equal(t, "3", ad.File(nil).Meta["alpha"])
	})
}

func TestAdapter_Save(t *testing.T) {
	t.Run("writes a readable adapter file", func(t *testing.T) {
		_, ad := trained(t)
		path := filepath.Join(t.TempDir(), "a.safetensors")
		require.NoError(t, ad.Save(path, Meta{"base": "toy"}))
		f, err := adapter.Read(path)
		require.NoError(t, err)
		assert.Equal(t, 2, f.Rank())
		assert.Equal(t, "toy", f.Meta["base"])
		assert.Len(t, f.Tensors, 4)
	})
	t.Run("unwritable path", func(t *testing.T) {
		_, ad := trained(t)
		assert.Error(t, ad.Save(filepath.Join(t.TempDir(), "missing", "a.safetensors"), nil))
	})
}

func TestLoad(t *testing.T) {
	t.Run("round trip onto a fresh model", func(t *testing.T) {
		_, ad := trained(t)
		path := filepath.Join(t.TempDir(), "a.safetensors")
		require.NoError(t, ad.Save(path, Meta{"step": "9"}))

		m := toyModel(2)
		got, meta, err := Load(m, path)
		require.NoError(t, err)
		assert.Equal(t, "9", meta["step"])
		assert.Equal(t, 2, got.Cfg.Rank)
		assert.Equal(t, float32(4), got.Cfg.Alpha)
		assert.Equal(t, []string{"blk.0.attn_q", "blk.1.attn_q"}, got.Cfg.Targets)
		assert.Equal(t, ad.Snapshot(), got.Snapshot())
		require.Len(t, got.Pairs, 2)
		assert.Same(t, got.Pairs[0].Layer, m.Linears[0].LoRA)
		assert.Equal(t, float32(2), got.Pairs[0].Layer.Scale)
		assert.True(t, got.Pairs[0].Layer.Enabled)
		assert.Nil(t, m.Linears[1].LoRA, "attn_v stays plain")
	})
	t.Run("missing file", func(t *testing.T) {
		_, _, err := Load(toyModel(1), filepath.Join(t.TempDir(), "none.safetensors"))
		assert.Error(t, err)
	})

	write := func(t *testing.T, f *adapter.File) string {
		t.Helper()
		path := filepath.Join(t.TempDir(), "a.safetensors")
		require.NoError(t, adapter.Write(path, f))
		return path
	}
	tensor := func(shape ...int) *adapter.Tensor {
		n := 1
		for _, d := range shape {
			n *= d
		}
		return &adapter.Tensor{Shape: shape, Data: make([]float32, n)}
	}
	cases := []struct {
		name    string
		meta    map[string]string
		tensors map[string]*adapter.Tensor
		want    string
	}{
		{"no rank", map[string]string{}, map[string]*adapter.Tensor{"blk.0.attn_q.lora_A": tensor(1, TOY_IN)}, "no valid rank"},
		{"A without B", map[string]string{"rank": "1"}, map[string]*adapter.Tensor{"blk.0.attn_q.lora_A": tensor(1, TOY_IN)}, "no lora_B"},
		{"A of the wrong width", map[string]string{"rank": "1"}, map[string]*adapter.Tensor{
			"blk.0.attn_q.lora_A": tensor(1, TOY_IN+1), "blk.0.attn_q.lora_B": tensor(TOY_OUT, 1)}, "lora_A\" has shape"},
		{"B of the wrong height", map[string]string{"rank": "1"}, map[string]*adapter.Tensor{
			"blk.0.attn_q.lora_A": tensor(1, TOY_IN), "blk.0.attn_q.lora_B": tensor(TOY_OUT+1, 1)}, "lora_B\" has shape"},
		{"no tensor of this model", map[string]string{"rank": "1"}, map[string]*adapter.Tensor{
			"blk.9.attn_q.lora_A": tensor(1, TOY_IN), "blk.9.attn_q.lora_B": tensor(TOY_OUT, 1)}, "contains no tensor"},
		{"a stray tensor", map[string]string{"rank": "1"}, map[string]*adapter.Tensor{
			"blk.0.attn_q.lora_A": tensor(1, TOY_IN), "blk.0.attn_q.lora_B": tensor(TOY_OUT, 1),
			"blk.9.attn_q.lora_A": tensor(1, TOY_IN)}, "has 3 tensors but only 2 matched"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := toyModel(1)
			got, meta, err := Load(m, write(t, &adapter.File{Meta: c.meta, Tensors: c.tensors}))
			require.Error(t, err)
			assert.Contains(t, err.Error(), c.want)
			assert.Nil(t, got)
			assert.Nil(t, meta)
		})
	}
}
