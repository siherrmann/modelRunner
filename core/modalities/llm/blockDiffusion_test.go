package llm

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// fakeForwardCall is one recorded blockForward call.
type fakeForwardCall struct {
	start  int
	tokens []int32
	head   bool
}

// fakeForward is a blockForward whose "model" predicts token 1000+position at every position, with a confidence
// that only depends on the position, and records every call.
type fakeForward struct {
	calls []fakeForwardCall
	conf  func(pos int) float32
}

func (f *fakeForward) forward(start int, tokens []int32, head bool) ([]int32, []float32, error) {
	f.calls = append(f.calls, fakeForwardCall{start, append([]int32(nil), tokens...), head})
	if !head {
		return nil, nil, nil
	}
	ids := make([]int32, len(tokens))
	conf := make([]float32, len(tokens))
	for i := range tokens {
		ids[i] = int32(1000 + start + i)
		conf[i] = f.conf(start + i)
	}
	return ids, conf, nil
}

const fakeMask = int32(-7)

func TestBlockDiffusionOptions_validate(t *testing.T) {
	for _, tc := range []struct {
		name string
		o    BlockDiffusionOptions
		ok   bool
	}{
		{"a trained block size and some passes are valid", BlockDiffusionOptions{32, 8}, true},
		{"the widest tile is valid", BlockDiffusionOptions{64, 1}, true},
		{"an empty block is rejected", BlockDiffusionOptions{0, 1}, false},
		{"a block wider than the tile mask is rejected", BlockDiffusionOptions{65, 1}, false},
		{"no passes is rejected", BlockDiffusionOptions{32, 0}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.o.validate()
			if tc.ok {
				assert.NoError(t, err)
			} else {
				assert.Error(t, err)
			}
		})
	}
}

func TestBlockDiffusion_generate(t *testing.T) {
	never := func(int32) bool { return false }
	t.Run("prefill, denoise and commit passes cover the aligned blocks", func(t *testing.T) {
		f := &fakeForward{conf: func(pos int) float32 { return float32(pos) }}
		d := blockDiffusion{BlockDiffusionOptions{BlockSize: 4, StepsPerBlock: 2}, fakeMask, never}
		prompt := []int32{1, 2, 3, 4, 5, 6}
		out, err := d.generate(context.Background(), prompt, 6, f.forward)
		require.NoError(t, err)
		assert.Equal(t, []int32{1006, 1007, 1008, 1009, 1010, 1011}, out)
		type span struct {
			start, n int
			head     bool
		}
		var got []span
		for _, c := range f.calls {
			got = append(got, span{c.start, len(c.tokens), c.head})
		}
		assert.Equal(t, []span{
			{0, 4, false}, {4, 2, false}, // the prompt, block by block
			{6, 2, true}, // the rest of the prompt's block: two tokens in two passes, one each
			{6, 2, true},
			{4, 4, false},              // commit: the whole aligned block, prompt tail included
			{8, 4, true}, {8, 4, true}, // a full block, two tokens per pass
		}, got, "the last block is not committed: nothing reads it")
	})
	t.Run("each pass fixes the most confident masked positions", func(t *testing.T) {
		f := &fakeForward{conf: func(pos int) float32 { return float32(-pos) }} // earlier positions are surer
		d := blockDiffusion{BlockDiffusionOptions{BlockSize: 4, StepsPerBlock: 2}, fakeMask, never}
		_, err := d.generate(context.Background(), []int32{1, 2, 3, 4}, 4, f.forward)
		require.NoError(t, err)
		require.Len(t, f.calls, 3)
		assert.Equal(t, []int32{fakeMask, fakeMask, fakeMask, fakeMask}, f.calls[1].tokens, "the block starts masked")
		assert.Equal(t, []int32{1004, 1005, fakeMask, fakeMask}, f.calls[2].tokens, "the two surest were fixed first")
	})
	t.Run("a stop token ends the run after its block is finished", func(t *testing.T) {
		f := &fakeForward{conf: func(pos int) float32 { return float32(-pos) }}
		d := blockDiffusion{BlockDiffusionOptions{BlockSize: 4, StepsPerBlock: 4}, fakeMask, func(t int32) bool { return t == 1005 }}
		out, err := d.generate(context.Background(), []int32{1, 2, 3, 4}, 8, f.forward)
		require.NoError(t, err)
		assert.Equal(t, []int32{1004, 1005, 1006, 1007}, out, "the stop token's block is denoised to the end, the next one never starts")
		require.Len(t, f.calls, 5, "one prompt pass and four denoising passes, no commit")
	})
	t.Run("a stop token fixed first does not cut the block's answer short", func(t *testing.T) {
		// The tail of the block is the surest, as a model padding a finished answer with EOS is.
		f := &fakeForward{conf: func(pos int) float32 { return float32(pos) }}
		d := blockDiffusion{BlockDiffusionOptions{BlockSize: 4, StepsPerBlock: 4}, fakeMask, func(t int32) bool { return t == 1007 }}
		out, err := d.generate(context.Background(), []int32{1, 2, 3, 4}, 8, f.forward)
		require.NoError(t, err)
		assert.Equal(t, []int32{1004, 1005, 1006, 1007}, out)
	})
	t.Run("a cancelled context stops before the next block", func(t *testing.T) {
		f := &fakeForward{conf: func(int) float32 { return 0 }}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		d := blockDiffusion{BlockDiffusionOptions{BlockSize: 4, StepsPerBlock: 1}, fakeMask, never}
		_, err := d.generate(ctx, []int32{1}, 4, f.forward)
		assert.ErrorIs(t, err, context.Canceled)
	})
	t.Run("an empty prompt is rejected", func(t *testing.T) {
		d := blockDiffusion{BlockDiffusionOptions{BlockSize: 4, StepsPerBlock: 1}, fakeMask, never}
		_, err := d.generate(context.Background(), nil, 4, (&fakeForward{}).forward)
		assert.Error(t, err)
	})
}

func TestTransferSchedule(t *testing.T) {
	t.Run("an even split", func(t *testing.T) {
		assert.Equal(t, []int{8, 8, 8, 8}, transferSchedule(32, 4))
	})
	t.Run("the remainder goes to the first passes", func(t *testing.T) {
		assert.Equal(t, []int{4, 3, 3}, transferSchedule(10, 3))
	})
	t.Run("fewer tokens than passes fix one per pass, then nothing", func(t *testing.T) {
		assert.Equal(t, []int{1, 1, 0, 0}, transferSchedule(2, 4))
	})
}

func TestMostConfident(t *testing.T) {
	block := []int32{fakeMask, 5, fakeMask, fakeMask}
	t.Run("only masked positions, highest confidence first", func(t *testing.T) {
		assert.Equal(t, []int{3, 0}, mostConfident(block, fakeMask, []float32{0.5, 0.99, 0.1, 0.9}, 2))
	})
	t.Run("at most the masked count", func(t *testing.T) {
		assert.Len(t, mostConfident(block, fakeMask, []float32{0, 0, 0, 0}, 10), 3)
	})
	t.Run("equal confidences keep position order", func(t *testing.T) {
		assert.Equal(t, []int{0, 2, 3}, mostConfident(block, fakeMask, []float32{0.5, 0.5, 0.5, 0.5}, 3))
	})
}

// writeDiffusionTokenizer writes a tokenizer.json holding <|im_end|> (id 2, a stop token) and <|mask|> (id 3), and a
// tokenizer_config.json whose mask_token is maskToken (raw JSON); it returns the config's path and the tokenizer.
func writeDiffusionTokenizer(t *testing.T, maskToken string) (string, *text.BPETokenizer) {
	t.Helper()
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(`{
		"vocab": {"a": 0, "b": 1},
		"added_tokens": [{"id": 2, "content": "<|im_end|>", "special": true}, {"id": 3, "content": "<|mask|>", "special": true}]
	}`), 0o644))
	cfg := filepath.Join(dir, "tokenizer_config.json")
	require.NoError(t, os.WriteFile(cfg, []byte(`{"mask_token": `+maskToken+`}`), 0o644))
	tok, err := LoadTokenizerFromJSON(filepath.Join(dir, "tokenizer.json"))
	require.NoError(t, err)
	tok.AddStopID(2)
	return cfg, tok
}

func TestResolveBlockDiffusion(t *testing.T) {
	opts := BlockDiffusionOptions{BlockSize: 32, StepsPerBlock: 8}
	diffusionCfg := formats.ModelConfig{BlockDiffusion: true}
	t.Run("an autoregressive checkpoint has no diffusion loop", func(t *testing.T) {
		d, err := resolveBlockDiffusion(formats.ModelConfig{}, BlockDiffusionOptions{}, "", nil)
		require.NoError(t, err)
		assert.Nil(t, d)
	})
	t.Run("options for an autoregressive checkpoint are an error", func(t *testing.T) {
		_, err := resolveBlockDiffusion(formats.ModelConfig{}, opts, "", nil)
		assert.Error(t, err)
	})
	t.Run("a block-diffusion checkpoint needs its options", func(t *testing.T) {
		_, err := resolveBlockDiffusion(diffusionCfg, BlockDiffusionOptions{}, "", nil)
		assert.Error(t, err)
	})
	t.Run("the mask token and stop tokens come from the tokenizer", func(t *testing.T) {
		cfg, tok := writeDiffusionTokenizer(t, `"<|mask|>"`)
		d, err := resolveBlockDiffusion(diffusionCfg, opts, cfg, tok)
		require.NoError(t, err)
		assert.Equal(t, opts, d.BlockDiffusionOptions)
		assert.Equal(t, int32(3), d.maskID)
		assert.True(t, d.stop(2))
		assert.False(t, d.stop(3))
	})
	t.Run("a mask token outside the vocabulary is an error", func(t *testing.T) {
		cfg, tok := writeDiffusionTokenizer(t, `"<|absent|>"`)
		_, err := resolveBlockDiffusion(diffusionCfg, opts, cfg, tok)
		assert.ErrorContains(t, err, "not in the vocabulary")
	})
}

func TestReadMaskToken(t *testing.T) {
	t.Run("a token string", func(t *testing.T) {
		cfg, _ := writeDiffusionTokenizer(t, `"<|mask|>"`)
		name, err := readMaskToken(cfg)
		require.NoError(t, err)
		assert.Equal(t, "<|mask|>", name)
	})
	t.Run("an added-token object", func(t *testing.T) {
		cfg, _ := writeDiffusionTokenizer(t, `{"content": "<|mask|>", "special": true}`)
		name, err := readMaskToken(cfg)
		require.NoError(t, err)
		assert.Equal(t, "<|mask|>", name)
	})
	t.Run("no mask token is an error", func(t *testing.T) {
		cfg, _ := writeDiffusionTokenizer(t, `null`)
		_, err := readMaskToken(cfg)
		assert.Error(t, err)
	})
	t.Run("a missing file is an error", func(t *testing.T) {
		_, err := readMaskToken(filepath.Join(t.TempDir(), "absent.json"))
		assert.Error(t, err)
	})
}

func TestModelRunner_decodeBlockDiffusion(t *testing.T) {
	t.Run("a model or request without block tiles is refused before any device work", func(t *testing.T) {
		mr := &ModelRunner{diffusion: &blockDiffusion{BlockDiffusionOptions: BlockDiffusionOptions{BlockSize: 4, StepsPerBlock: 1}}}
		_, err := mr.decodeBlockDiffusion(context.Background(), []int32{1}, 4, nil, nil, blockDiffusionEngine{supported: false})
		assert.ErrorContains(t, err, "LLaMA-family")
	})
	// The device path is checked against the PyTorch reference in modelrunner/tests/blockDiffusion_test.go.
}
