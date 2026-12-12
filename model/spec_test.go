package model

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestModelSpec_GetHeadDim(t *testing.T) {
	cases := []struct {
		name string
		spec ModelSpec
		want int
	}{
		{"explicit head dim wins", ModelSpec{HiddenDim: 4096, HeadCount: 32, HeadDim: 256}, 256},
		{"derived from hidden/heads", ModelSpec{HiddenDim: 4096, HeadCount: 32}, 128},
		{"integer division truncates", ModelSpec{HiddenDim: 100, HeadCount: 3}, 33},
		{"empty falls back to 64", ModelSpec{}, 64},
		{"hidden without heads falls back to 64", ModelSpec{HiddenDim: 4096}, 64},
		{"negative head dim ignored", ModelSpec{HeadDim: -1, HiddenDim: 64, HeadCount: 2}, 32},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, tc.spec.GetHeadDim())
		})
	}
}

func TestModelSpec_GetKVHeadCount(t *testing.T) {
	cases := []struct {
		name string
		spec ModelSpec
		want int
	}{
		{"explicit kv heads (GQA)", ModelSpec{HeadCount: 32, KVHeadCount: 8}, 8},
		{"defaults to head count (MHA)", ModelSpec{HeadCount: 32}, 32},
		{"empty is zero", ModelSpec{}, 0},
		{"negative kv ignored", ModelSpec{HeadCount: 4, KVHeadCount: -2}, 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, tc.spec.GetKVHeadCount())
		})
	}

	t.Run("weight containers are zero-safe", func(t *testing.T) {
		var a SelfAttentionWeights
		assert.Nil(t, a.QueryWeight)
		assert.Nil(t, a.KeyWeight)
		assert.Nil(t, a.ValueWeight)
		assert.Nil(t, a.OutWeight)
		assert.Nil(t, a.QueryBias)
		var c CrossAttentionWeights
		assert.Nil(t, c.QueryWeight)
		assert.Nil(t, c.OutWeight)
		var f FeedForwardWeights
		assert.Nil(t, f.GateWeight)
		assert.Nil(t, f.UpWeight)
		assert.Nil(t, f.DownWeight)
		var b TransformerBlockWeights
		assert.Nil(t, b.Attn1.QueryWeight)
		assert.Nil(t, b.Attn2.OutWeight)
		assert.Nil(t, b.FFN.UpWeight)
		assert.Nil(t, b.Norm1Weight)
		assert.NotPanics(t, func() {
			var s SpatialTransformerWeights
			var r ResNet2DWeights
			var fc FastConformerWeights
			_, _, _ = s, r, fc
		})
	})
}
