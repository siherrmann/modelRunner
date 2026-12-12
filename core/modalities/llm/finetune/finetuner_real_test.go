package finetune_test

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/modalities/llm/finetune"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/require"
)

// realModel is one checkpoint family the real-model tests can run.
type realModel struct {
	name     string
	path     string // checkpoint path relative to this package
	chat     string // chat format with one %s for the user message
	endTok   string // end-of-turn marker the answer finishes with
	bos      bool
	targets  []string
	minLayer int
}

var realModels = []realModel{
	{
		name: "gemma4_e4b", path: filepath.Join("..", "..", "..", "..", ".cache", "gemma-4-E4B-it-Q4_K_M.gguf"),
		chat: "<|turn>user\n%s<turn|>\n<|turn>model\n", endTok: "<turn|>", bos: true, targets: []string{"attn_q", "attn_v"}, minLayer: 30,
	},
	{
		name: "gemma4_e2b", path: filepath.Join("..", "..", "..", "..", ".cache", "gemma-4-E2B-it-Q4_K_M.gguf"),
		chat: "<|turn>user\n%s<turn|>\n<|turn>model\n", endTok: "<turn|>", bos: true, targets: []string{"attn_q", "attn_v"}, minLayer: 25,
	},
	{
		name: "ternary_bonsai_27b", path: filepath.Join("..", "..", "..", "..", ".cache", "Ternary-Bonsai-2-27B-PQ2_0.gguf"),
		chat: "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", endTok: "<|im_end|>",
		targets: []string{"attn_q", "attn_v", "attn_qkv", "ssm_out", "ffn_down"}, minLayer: 56,
	},
	{
		name: "qwen38_27b_q4_0", path: filepath.Join("..", "..", "..", "..", ".cache", "Qwen3.8-27B-Q4_0.gguf"),
		chat: "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", endTok: "<|im_end|>",
		targets: []string{"attn_q", "attn_v", "attn_qkv", "ssm_out", "ffn_down"}, minLayer: 56,
	},
}

// openReal opens a real checkpoint on the default device, or skips: the tests need CODER_E2E=1 because each loads gigabytes.
func openReal(t *testing.T, m realModel) *finetune.FineTuner {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoints on the real backend: set CODER_E2E=1")
	}
	path := m.path
	if st, err := os.Stat(path); err != nil || st.Size() < 1<<30 {
		t.Skipf("no real checkpoint at %s", path)
	}
	f, err := finetune.New(path, finetune.Options{Platform: gpuer.PLATFORM_AUTO, Log: os.Stderr})
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	return f
}

// TestRealModels runs each real checkpoint present on this machine end to end: fluent English out of the training graph, the loss path
// agreeing with generation, a LoRA that makes a wrong answer likely, and the base model back once the adapter is cleared.
func TestRealModels(t *testing.T) {
	for _, m := range realModels {
		t.Run(m.name, func(t *testing.T) {
			f := openReal(t, m)
			prompt := strings.Replace(m.chat, "%s", "What is the capital of France?", 1)
			text, err := f.Generate(prompt, 12, m.bos)
			require.NoError(t, err)
			t.Logf("generated: %q (device %s)", text, f.Info().Device)
			require.Contains(t, text, "Paris", "not a fluent answer")

			choices, err := f.CreateChoice(context.Background(), []string{prompt + "The capital of France is"}, []string{" Paris", " Berlin", " Madrid"}, m.bos)
			require.NoError(t, err)
			best, p := choices[0].Best()
			t.Logf("decision %v", choices[0].P)
			require.Equal(t, 0, best, "the decision picks Paris")
			require.Greater(t, p, 0.9)

			answer := func(a string) []model.TrainExample {
				return []model.TrainExample{{Segments: []model.TrainSegment{{Text: prompt}, {Text: a + m.endTok, Train: true}}}}
			}
			_, right, err := f.EvaluateAdapter(context.Background(), "", answer("The capital of France is **Paris**."), 0, m.bos)
			require.NoError(t, err)
			wrongEx := answer("The capital of France is **Berlin**.")
			_, wrong, err := f.EvaluateAdapter(context.Background(), "", wrongEx, 0, m.bos)
			require.NoError(t, err)
			t.Logf("loss own answer %.3f, wrong answer %.3f", right.Loss, wrong.Loss)
			require.True(t, right.Loss < 1.5 && wrong.Loss > 2*right.Loss, "loss path disagrees with generation: right %.3f wrong %.3f", right.Loss, wrong.Loss)

			o := model.DefaultTrainOptions()
			o.Out = filepath.Join(t.TempDir(), "a.safetensors")
			o.LoRA = model.LoRAOptions{Rank: 8, Alpha: 16, Targets: m.targets, MinLayer: m.minLayer, Seed: 1}
			o.Frozen = model.FrozenCacheOptions{}
			o.LR, o.Schedule, o.Warmup, o.Epochs, o.Batch, o.MaxLen, o.BOS = 5e-4, model.LR_SCHEDULE_CONSTANT, 0, 8, 1, 64, m.bos
			_, err = f.CreateAdapter(context.Background(), wrongEx, nil, o)
			require.NoError(t, err)
			_, after, err := f.EvaluateAdapter(context.Background(), o.Out, wrongEx, 0, m.bos)
			require.NoError(t, err)
			t.Logf("wrong-answer loss after LoRA: %.3f -> %.3f", wrong.Loss, after.Loss)
			require.Less(t, after.Loss, wrong.Loss*0.5, "LoRA barely moved the loss")

			_, off, err := f.EvaluateAdapter(context.Background(), "", wrongEx, 0, m.bos)
			require.NoError(t, err)
			require.InDelta(t, wrong.Loss, off.Loss, 2e-3, "clearing the adapter must restore the base loss")
		})
	}
}

// TestRealBench prints where LoRA training spends its time on the real Gemma model (FINETUNE_REAL=1). It asserts nothing about speed.
func TestRealBench(t *testing.T) {
	f := openReal(t, realModels[0])
	o := model.DefaultBenchOptions()
	o.Tokens, o.Seqs, o.LoRA.MinLayer = 512, 3, 30
	res, err := f.BenchAdapter(context.Background(), o)
	require.NoError(t, err)
	t.Logf("%.2f s/seq, %.0f tok/s\n%s", res.SecondsPerSeq, res.TokensPerSecond, res.Report)
}
