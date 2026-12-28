package llmtest

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// WriteTinyQwen35GGUF writes a small random-weight qwen35 checkpoint -- Gated
// DeltaNet layers with a full-attention layer every fourth block, the shape of the
// real Qwen3.5/Bonsai models at toy size -- so the hybrid path (recurrent state,
// padding rows, prefix checkpoints, speculative rollback) can be exercised end to
// end on the CPU backend and on a real GPU, with no model download.
func WriteTinyQwen35GGUF(t *testing.T, numLayers int, seed int64) string {
	t.Helper()
	const (
		embDim    = 64
		nHeads    = 4
		nKVHeads  = 2
		headDim   = 32
		ffnDim    = 128
		vocab     = 8
		convK     = 4
		kGroups   = 2
		vHeads    = 4
		stateSize = 8
	)
	valueDim := vHeads * stateSize
	convDim := 2*kGroups*stateSize + valueDim

	meta := map[string]any{
		"general.architecture":                    "qwen35",
		"qwen35.context_length":                   uint32(512),
		"qwen35.embedding_length":                 uint32(embDim),
		"qwen35.block_count":                      intconv.To[uint32](numLayers),
		"qwen35.attention.head_count":             uint32(nHeads),
		"qwen35.attention.head_count_kv":          uint32(nKVHeads),
		"qwen35.attention.key_length":             uint32(headDim),
		"qwen35.attention.value_length":           uint32(headDim),
		"qwen35.attention.layer_norm_rms_epsilon": float32(1e-6),
		"qwen35.feed_forward_length":              uint32(ffnDim),
		"qwen35.full_attention_interval":          uint32(4),
		"qwen35.rope.dimension_count":             uint32(8),
		"qwen35.rope.freq_base":                   float32(10000),
		"qwen35.ssm.conv_kernel":                  uint32(convK),
		"qwen35.ssm.group_count":                  uint32(kGroups),
		"qwen35.ssm.inner_size":                   uint32(valueDim),
		"qwen35.ssm.state_size":                   uint32(stateSize),
		"qwen35.ssm.time_step_rank":               uint32(vHeads),
		"tokenizer.ggml.tokens":                   []string{"<unk>", "<s>", "</s>", "[PAD]", "<|im_start|>", "<turn|>", "hello", "world"},
		"tokenizer.ggml.scores":                   []float32{0, 0, 0, 0, 0, 0, 0, 0},
		"text.ggml.model":                         "llama",
		"general.alignment":                       uint64(32),
	}

	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	vals := func(n int, scale, offset float64) []byte {
		b := make([]byte, n*4)
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(float32(rng.NormFloat64()*scale+offset)))
		}
		return b
	}
	w := func(n int) []byte { return vals(n, 0.15, 0) }
	ones := func(n int) []byte { return vals(n, 0, 1) }

	type tensor = struct {
		Name string
		Dims []uint64
		Type uint32
		Data []byte
	}
	tensors := []tensor{
		{"token_embd.weight", []uint64{embDim, vocab}, 0, w(embDim * vocab)},
		{"output_norm.weight", []uint64{embDim}, 0, ones(embDim)},
		{"output.weight", []uint64{embDim, vocab}, 0, w(embDim * vocab)},
	}
	for l := 0; l < numLayers; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		tensors = append(tensors,
			tensor{p + "attn_norm.weight", []uint64{embDim}, 0, ones(embDim)},
			tensor{p + "post_attention_norm.weight", []uint64{embDim}, 0, ones(embDim)},
			tensor{p + "ffn_gate.weight", []uint64{embDim, ffnDim}, 0, w(embDim * ffnDim)},
			tensor{p + "ffn_up.weight", []uint64{embDim, ffnDim}, 0, w(embDim * ffnDim)},
			tensor{p + "ffn_down.weight", []uint64{ffnDim, embDim}, 0, w(ffnDim * embDim)},
		)
		if (l+1)%4 == 0 {
			tensors = append(tensors,
				tensor{p + "attn_q.weight", []uint64{embDim, nHeads * headDim * 2}, 0, w(embDim * nHeads * headDim * 2)},
				tensor{p + "attn_k.weight", []uint64{embDim, nKVHeads * headDim}, 0, w(embDim * nKVHeads * headDim)},
				tensor{p + "attn_v.weight", []uint64{embDim, nKVHeads * headDim}, 0, w(embDim * nKVHeads * headDim)},
				tensor{p + "attn_output.weight", []uint64{nHeads * headDim, embDim}, 0, w(nHeads * headDim * embDim)},
				tensor{p + "attn_q_norm.weight", []uint64{headDim}, 0, ones(headDim)},
				tensor{p + "attn_k_norm.weight", []uint64{headDim}, 0, ones(headDim)},
			)
			continue
		}
		tensors = append(tensors,
			tensor{p + "attn_qkv.weight", []uint64{embDim, uint64(convDim)}, 0, w(embDim * convDim)},
			tensor{p + "attn_gate.weight", []uint64{embDim, uint64(valueDim)}, 0, w(embDim * valueDim)},
			tensor{p + "ssm_conv1d.weight", []uint64{convK, uint64(convDim)}, 0, w(convK * convDim)},
			tensor{p + "ssm_alpha.weight", []uint64{embDim, vHeads}, 0, w(embDim * vHeads)},
			tensor{p + "ssm_beta.weight", []uint64{embDim, vHeads}, 0, w(embDim * vHeads)},
			tensor{p + "ssm_a", []uint64{vHeads}, 0, vals(vHeads, 0.2, -1)},
			tensor{p + "ssm_dt.bias", []uint64{vHeads}, 0, vals(vHeads, 0.2, 0)},
			tensor{p + "ssm_norm.weight", []uint64{stateSize}, 0, ones(stateSize)},
			tensor{p + "ssm_out.weight", []uint64{uint64(valueDim), embDim}, 0, w(valueDim * embDim)},
		)
	}

	raw := createTestGGUF(t, meta, tensors)
	path := filepath.Join(t.TempDir(), "tiny-qwen35.gguf")
	require.NoError(t, os.WriteFile(path, raw, 0o600))
	return path
}
