package resolver

import (
	"strconv"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewResolver(t *testing.T) {
	t.Run("with provider", func(t *testing.T) {
		p := &fakeProvider{}
		r := NewResolver(p)
		require.NotNil(t, r)
		assert.Same(t, p, r.provider)
		assert.NotNil(t, r.cache)
		assert.NotNil(t, r.compiledPatterns)
		assert.NotEmpty(t, r.aliasTable)
	})
	t.Run("nil provider", func(t *testing.T) {
		r := NewResolver(nil)
		require.NotNil(t, r)
		assert.Nil(t, r.provider)
		assert.NotEmpty(t, r.aliasTable)
	})
}

func TestResolver_registerDefaultAliases(t *testing.T) {
	r := &Resolver{aliasTable: map[string][]string{}}
	r.registerDefaultAliases()
	t.Run("registers known families", func(t *testing.T) {
		for _, k := range []string{"conv_in.weight", "conv_in.bias", "conv_out.weight", "conv_out.bias",
			"unet.down.attn1.to_q", "llm.attn_q", "llm.attn_k", "llm.attn_v", "llm.attn_output",
			"llm.token_embd", "llm.output_norm", "llm.output_head", "clip.layer.q_proj",
			"flux.double_blocks", "flux.single_blocks", "vae.decoder.conv_in", "vae.decoder.conv_out",
			"audio.subsampling.conv", "audio.encoder.block", "audio.ctc.decoder"} {
			assert.NotEmpty(t, r.aliasTable[k], k)
		}
	})
	t.Run("indexed templates contain a placeholder", func(t *testing.T) {
		for _, tmpl := range r.aliasTable["llm.attn_q"] {
			assert.Contains(t, tmpl, "%d")
		}
	})
	t.Run("idempotent", func(t *testing.T) {
		n := len(r.aliasTable)
		r.registerDefaultAliases()
		assert.Len(t, r.aliasTable, n)
	})
}

func TestResolver_ResolveKey(t *testing.T) {
	t.Run("alias resolves to first present template", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"input_blocks.0.0.weight", "conv_in.weight"}})
		assert.Equal(t, "input_blocks.0.0.weight", r.ResolveKey("conv_in.weight"))
	})
	t.Run("alias falls through to later template", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"conv_in.weight"}})
		assert.Equal(t, "conv_in.weight", r.ResolveKey("conv_in.weight"))
	})
	t.Run("literal key present", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"custom.tensor"}})
		assert.Equal(t, "custom.tensor", r.ResolveKey("custom.tensor"))
	})
	t.Run("unknown key returned unchanged", func(t *testing.T) {
		r := NewResolver(&fakeProvider{})
		assert.Equal(t, "nope", r.ResolveKey("nope"))
	})
	t.Run("nil provider returns key", func(t *testing.T) {
		r := NewResolver(nil)
		assert.Equal(t, "conv_in.weight", r.ResolveKey("conv_in.weight"))
	})
	t.Run("result is cached", func(t *testing.T) {
		p := &fakeProvider{names: []string{"input_blocks.0.0.weight"}}
		r := NewResolver(p)
		assert.Equal(t, "input_blocks.0.0.weight", r.ResolveKey("conv_in.weight"))
		p.names = nil
		assert.Equal(t, "input_blocks.0.0.weight", r.ResolveKey("conv_in.weight"))
	})
	t.Run("concurrent use", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"input_blocks.0.0.weight"}})
		var wg sync.WaitGroup
		for i := 0; i < 16; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				assert.Equal(t, "input_blocks.0.0.weight", r.ResolveKey("conv_in.weight"))
			}()
		}
		wg.Wait()
	})
}

func TestResolver_ResolveIndexed(t *testing.T) {
	t.Run("alias template", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"model.layers.3.self_attn.k_proj.weight"}})
		assert.Equal(t, "model.layers.3.self_attn.k_proj.weight", r.ResolveIndexed("llm.attn_k", 3))
	})
	t.Run("plain name without placeholder", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"token_embd.weight"}})
		assert.Equal(t, "token_embd.weight", r.ResolveIndexed("llm.token_embd", 0))
		assert.Equal(t, "token_embd.weight", r.ResolveIndexed("token_embd.weight", 0))
	})
	t.Run("alias prefers first matching template", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"}})
		assert.Equal(t, "blk.0.attn_q.weight", r.ResolveIndexed("llm.attn_q", 0))
	})
	t.Run("direct pattern", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"blk.2.attn_q.weight"}})
		assert.Equal(t, "blk.2.attn_q.weight", r.ResolveIndexed("blk.%d.attn_q.weight", 2))
	})
	t.Run("regex fallback is case insensitive", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"x", "Foo.7.BAR"}})
		got := r.ResolveIndexed("foo.%d.bar", 5)
		assert.Equal(t, "Foo.7.BAR", got)
		assert.Contains(t, r.compiledPatterns, "foo.%d.bar")
	})
	t.Run("not found returns formatted candidate", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"other"}})
		assert.Equal(t, "foo.4.bar", r.ResolveIndexed("foo.%d.bar", 4))
	})
	t.Run("nil provider", func(t *testing.T) {
		r := NewResolver(nil)
		assert.Equal(t, "foo.4.bar", r.ResolveIndexed("foo.%d.bar", 4))
	})
	t.Run("result cached per index", func(t *testing.T) {
		p := &fakeProvider{names: []string{"blk.0.attn_q.weight", "blk.1.attn_q.weight"}}
		r := NewResolver(p)
		assert.Equal(t, "blk.0.attn_q.weight", r.ResolveIndexed("llm.attn_q", 0))
		assert.Equal(t, "blk.1.attn_q.weight", r.ResolveIndexed("llm.attn_q", 1))
		p.names = nil
		assert.Equal(t, "blk.0.attn_q.weight", r.ResolveIndexed("llm.attn_q", 0))
	})
}

func TestResolver_DetectArchitecture(t *testing.T) {
	cases := map[string]struct {
		names []string
		want  string
	}{
		"audio":            {[]string{"pre_encode.weight"}, "audio_fastconformer"},
		"audio2":           {[]string{"decoder.decoder_layers.0.weight"}, "audio_fastconformer"},
		"flux":             {[]string{"double_blocks.0.weight"}, "flux_mmdit"},
		"flux2":            {[]string{"single_blocks.0.weight"}, "flux_mmdit"},
		"unet":             {[]string{"input_blocks.0.weight"}, "sd_unet"},
		"unet2":            {[]string{"middle_block.0.weight"}, "sd_unet"},
		"llm":              {[]string{"blk.0.weight"}, "llm_transformer"},
		"llm2":             {[]string{"model.layers.0.x"}, "llm_transformer"},
		"vae":              {[]string{"first_stage_model.weight"}, "sd_vae"},
		"vae2":             {[]string{"post_quant_conv.weight"}, "sd_vae"},
		"clip":             {[]string{"cond_stage_model.weight"}, "clip_vit"},
		"clip2":            {[]string{"text_encoders.a"}, "clip_vit"},
		"vlm":              {[]string{"vision_model.weight"}, "vlm_siglip"},
		"vlm2":             {[]string{"modality_projection.w"}, "vlm_siglip"},
		"unknown":          {[]string{"foo", "bar"}, "unknown"},
		"empty":            {nil, "unknown"},
		"first match wins": {[]string{"vision_model.w", "double_blocks.0"}, "vlm_siglip"},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, c.want, NewResolver(&fakeProvider{names: c.names}).DetectArchitecture())
		})
	}
	t.Run("nil provider", func(t *testing.T) {
		assert.Equal(t, "unknown", NewResolver(nil).DetectArchitecture())
	})
}

func TestResolver_FindSimilarKeys(t *testing.T) {
	p := &fakeProvider{names: []string{"a.q_proj.weight", "b.K_PROJ.weight", "c.q_proj.bias", "a.q_proj.weight"}}
	t.Run("matches last part case insensitively", func(t *testing.T) {
		got := NewResolver(p).FindSimilarKeys("x.Q_PROJ", 10)
		assert.Equal(t, []string{"a.q_proj.weight", "c.q_proj.bias"}, got)
	})
	t.Run("deduplicates", func(t *testing.T) {
		got := NewResolver(p).FindSimilarKeys("weight", 10)
		assert.Equal(t, []string{"a.q_proj.weight", "b.K_PROJ.weight"}, got)
	})
	t.Run("respects limit", func(t *testing.T) {
		got := NewResolver(p).FindSimilarKeys("proj", 1)
		assert.Len(t, got, 1)
	})
	t.Run("non-positive limit defaults to 10", func(t *testing.T) {
		names := make([]string, 15)
		for i := range names {
			names[i] = "w" + strconv.Itoa(i) + ".weight"
		}
		got := NewResolver(&fakeProvider{names: names}).FindSimilarKeys("weight", 0)
		assert.Len(t, got, 10)
	})
	t.Run("no match", func(t *testing.T) {
		assert.Empty(t, NewResolver(p).FindSimilarKeys("zzz", 5))
	})
	t.Run("nil provider", func(t *testing.T) {
		assert.Nil(t, NewResolver(nil).FindSimilarKeys("key", 5))
	})
}

func TestResolver_ResolveRequiredKey(t *testing.T) {
	t.Run("found via alias", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"input_blocks.0.0.weight"}})
		got, err := r.ResolveRequiredKey("conv_in.weight")
		require.NoError(t, err)
		assert.Equal(t, "input_blocks.0.0.weight", got)
	})
	t.Run("found literally", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"my.weight"}})
		got, err := r.ResolveRequiredKey("my.weight")
		require.NoError(t, err)
		assert.Equal(t, "my.weight", got)
	})
	t.Run("missing reports similar keys", func(t *testing.T) {
		r := NewResolver(&fakeProvider{names: []string{"other.weight"}})
		got, err := r.ResolveRequiredKey("missing.weight")
		require.Error(t, err)
		assert.Empty(t, got)
		assert.ErrorContains(t, err, "missing.weight")
		assert.ErrorContains(t, err, "other.weight")
	})
	t.Run("nil provider never errors", func(t *testing.T) {
		got, err := NewResolver(nil).ResolveRequiredKey("anything")
		require.NoError(t, err)
		assert.Equal(t, "anything", got)
	})
}

func Test_formatIndexed(t *testing.T) {
	t.Run("placeholder substituted", func(t *testing.T) {
		assert.Equal(t, "blk.3.attn_q.weight", formatIndexed("blk.%d.attn_q.weight", 3))
	})
	t.Run("plain name unchanged", func(t *testing.T) {
		assert.Equal(t, "token_embd.weight", formatIndexed("token_embd.weight", 3))
	})
}
