package tests

// blockDiffusion_test.go checks block-diffusion decoding (modalities/llm/blockDiffusion.go) end to end against the
// PyTorch reference of modalities/llm/testdata/gen_blockdiffusion_reference.py, which runs the checkpoint's own model
// card sampler on dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1.

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// blockDiffusionReference is blockdiffusion_reference.json.
type blockDiffusionReference struct {
	BlockSize int     `json:"block_size"`
	MaskID    int32   `json:"mask_id"`
	EOSID     int32   `json:"eos_id"`
	PromptIDs []int32 `json:"prompt_ids"`
	Cases     []struct {
		Steps        int     `json:"steps"`
		MaxNewTokens int     `json:"max_new_tokens"`
		IDs          []int32 `json:"ids"`
	} `json:"cases"`
}

// loadBlockDiffusionReference reads blockdiffusion_reference.json.
func loadBlockDiffusionReference(t testing.TB) blockDiffusionReference {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "core", "modalities", "llm", "testdata", "blockdiffusion_reference.json"))
	require.NoError(t, err)
	var ref blockDiffusionReference
	require.NoError(t, json.Unmarshal(raw, &ref))
	return ref
}

func TestBlockDiffusion_MatchesReference(t *testing.T) {
	requireE2E(t)
	dir := filepath.Join("..", ".cache", "Qwen3-0.6B-diffusion-bd3lm-v0.1")
	cachedModelPath(t, filepath.Join("Qwen3-0.6B-diffusion-bd3lm-v0.1", "model.safetensors"))
	ref := loadBlockDiffusionReference(t)

	for _, c := range ref.Cases {
		// The reference's steps cover the whole answer; the runner's are per block.
		steps := c.Steps / int(math.Ceil(float64(c.MaxNewTokens)/float64(ref.BlockSize)))
		t.Run(fmt.Sprintf("%d tokens per pass", ref.BlockSize/steps), func(t *testing.T) {
			mr, err := llm.NewModelRunner(dir, llm.RunnerOptions{
				Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, KVQuant: "fp32",
				BlockDiffusion: llm.BlockDiffusionOptions{BlockSize: ref.BlockSize, StepsPerBlock: steps},
			})
			require.NoError(t, err)
			defer mr.Close()

			var want []int32
			for _, id := range c.IDs {
				if id == ref.EOSID {
					break
				}
				if id != ref.MaskID {
					want = append(want, id)
				}
			}
			require.Len(t, want, c.MaxNewTokens, "the reference answer runs the whole budget, so every block is checked")
			wantText, err := mr.Tokenizer.Decode(want)
			require.NoError(t, err)

			got, err := mr.GenerateBatched(context.Background(), [][]int32{ref.PromptIDs}, text.SamplingConfig{}, c.MaxNewTokens, nil, nil, nil)
			require.NoError(t, err)
			assert.Equal(t, wantText, got[0])
		})
	}
}

// BenchmarkBlockDiffusion_VsAutoregressive measures block-diffusion decoding against token-by-token decoding of the
// model it was converted from (Qwen3-0.6B), on the reference prompt with the same KV format and weights. This machine
// throttles under sustained load, so each iteration runs the two in ABBA order (autoregressive, diffusion, diffusion,
// autoregressive) and the reported ratio comes from pairs that ran under the same conditions; -benchtime=Nx sets the
// number of ABBA blocks.
func BenchmarkBlockDiffusion_VsAutoregressive(b *testing.B) {
	requireE2E(b)
	arDir := filepath.Join("..", ".cache", "Qwen3-0.6B")
	cachedModelPath(b, filepath.Join("Qwen3-0.6B", "model.safetensors"))
	dDir := filepath.Join("..", ".cache", "Qwen3-0.6B-diffusion-bd3lm-v0.1")
	cachedModelPath(b, filepath.Join("Qwen3-0.6B-diffusion-bd3lm-v0.1", "model.safetensors"))
	ref := loadBlockDiffusionReference(b)
	const maxNew = 256
	opts := llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, KVQuant: "fp32"}

	// run generates once and returns the generated tokens and the wall-clock time of the whole call.
	run := func(b *testing.B, mr *llm.ModelRunner) (int, time.Duration) {
		var st llm.BatchedStats
		t0 := time.Now()
		_, err := mr.GenerateBatched(context.Background(), [][]int32{ref.PromptIDs}, text.SamplingConfig{}, maxNew, nil, &st, nil)
		require.NoError(b, err)
		return st.DecodeTokens, time.Since(t0)
	}
	ar, err := llm.NewModelRunner(arDir, opts)
	require.NoError(b, err)
	defer ar.Close()
	run(b, ar) // programs compile on the first call

	for _, steps := range []int{32, 8, 4, 2} {
		b.Run(fmt.Sprintf("%d_tokens_per_pass", ref.BlockSize/steps), func(b *testing.B) {
			o := opts
			o.BlockDiffusion = llm.BlockDiffusionOptions{BlockSize: ref.BlockSize, StepsPerBlock: steps}
			d, err := llm.NewModelRunner(dDir, o)
			require.NoError(b, err)
			defer d.Close()
			run(b, d)
			b.ReportAllocs()
			b.ResetTimer()
			var arTok, dTok int
			var arDur, dDur time.Duration
			for range b.N {
				for _, mr := range []*llm.ModelRunner{ar, d, d, ar} {
					n, dur := run(b, mr)
					if mr == ar {
						arTok, arDur = arTok+n, arDur+dur
					} else {
						dTok, dDur = dTok+n, dDur+dur
					}
				}
			}
			arRate, dRate := float64(arTok)/arDur.Seconds(), float64(dTok)/dDur.Seconds()
			b.ReportMetric(arRate, "ar_tok/s")
			b.ReportMetric(dRate, "diffusion_tok/s")
			b.ReportMetric(dRate/arRate, "speedup")
			b.ReportMetric(float64(dTok)/float64(2*b.N), "diffusion_tokens")
			b.ReportMetric(float64(arTok)/float64(2*b.N), "ar_tokens")
		})
	}
}
