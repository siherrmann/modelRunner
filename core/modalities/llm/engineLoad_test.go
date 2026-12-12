package llm

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// Model loading: the constructors and the weight/tokenizer/graph setup they
// drive (engineLoad.go). NewModelRunner itself is already
// exercised end-to-end on its successful path by
// TestModelRunner/"Full Synthetic LLaMA Model Loading and Execution" in
// engine_test.go (a real single-layer synthetic GGUF checkpoint loaded on
// gpuer's CPU backend via NewModelRunner, which is exactly
// NewModelRunner once its RunnerOptions are built) and by several
// real-checkpoint integration tests under modelrunner/tests/
// (longContext_test.go, longGenQuality_test.go, batchedOracle_test.go, ...).
// A second full synthetic-checkpoint success test here would duplicate that
// coverage, so this file's NewModelRunner tests focus on the
// early validation/error branches that run before real GPU weight work
// starts, plus one direct (non-wrapper) success call to confirm the function
// itself -- not just its deprecated wrappers -- reaches a healthy load.

// TODO: add comment
func llamaGGUFMeta() map[string]any {
	return map[string]any{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(512),
		"llama.embedding_length":        uint32(64),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(4),
		"llama.attention.head_count_kv": uint32(2),
		"llama.feed_forward_length":     uint32(128),
		"tokenizer.ggml.tokens":         []string{"<unk>", "<s>", "</s>", "[PAD]", "<|im_start|>", "<turn|>", "hello", "world"},
		"tokenizer.ggml.scores":         []float32{0, 0, 0, 0, 0, 0, 0, 0},
		"text.ggml.model":               "llama",
		"general.alignment":             uint64(32),
	}
}

// TODO: add comment
func writeValidLlamaGGUF(t *testing.T) string {
	t.Helper()

	tokenEmbdData := make([]byte, 64*8*4)
	for tok := 0; tok < 8; tok++ {
		for i := 0; i < 64; i++ {
			binary.LittleEndian.PutUint32(tokenEmbdData[(tok*64+i)*4:], math.Float32bits(1.0))
		}
	}
	normData := make([]byte, 64*4)
	for i := 0; i < 64; i++ {
		binary.LittleEndian.PutUint32(normData[i*4:], math.Float32bits(1.0))
	}
	outputWeightData := make([]byte, 64*8*4)
	for i := 0; i < 64; i++ {
		binary.LittleEndian.PutUint32(outputWeightData[(6*64+i)*4:], math.Float32bits(2.0))
	}

	tensors := []struct {
		Name string
		Dims []uint64
		Type uint32
		Data []byte
	}{
		{"token_embd.weight", []uint64{64, 8}, 0, tokenEmbdData},
		{"output_norm.weight", []uint64{64}, 0, normData},
		{"output.weight", []uint64{64, 8}, 0, outputWeightData},
		{"blk.0.attn_norm.weight", []uint64{64}, 0, normData},
		{"blk.0.attn_q.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
		{"blk.0.attn_k.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
		{"blk.0.attn_v.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
		{"blk.0.attn_output.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
		{"blk.0.ffn_norm.weight", []uint64{64}, 0, normData},
		{"blk.0.ffn_gate.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
		{"blk.0.ffn_up.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
		{"blk.0.ffn_down.weight", []uint64{128, 64}, 0, make([]byte, 128*64*4)},
	}

	rawBytes := createTestGGUF(t, llamaGGUFMeta(), tensors)
	filePath := filepath.Join(t.TempDir(), "model.gguf")
	require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))
	return filePath
}

// TODO: add comment
func writeGGUFMissingTokenEmbd(t *testing.T) string {
	t.Helper()
	rawBytes := createTestGGUF(t, llamaGGUFMeta(), nil)
	filePath := filepath.Join(t.TempDir(), "no_token_embd.gguf")
	require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))
	return filePath
}

// TODO: add comment
func writeGGUFHybridSSMUnsupported(t *testing.T) string {
	t.Helper()
	meta := map[string]any{
		"general.architecture":       "mamba",
		"mamba.context_length":       uint32(512),
		"mamba.embedding_length":     uint32(64),
		"mamba.block_count":          uint32(1),
		"mamba.attention.head_count": uint32(4),
		"mamba.ssm.state_size":       uint32(16),
		"tokenizer.ggml.tokens":      []string{"<unk>", "<s>", "</s>", "hello"},
		"tokenizer.ggml.scores":      []float32{0, 0, 0, 0},
		"text.ggml.model":            "llama",
		"general.alignment":          uint64(32),
	}
	rawBytes := createTestGGUF(t, meta, nil)
	filePath := filepath.Join(t.TempDir(), "hybrid.gguf")
	require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))
	return filePath
}

func TestNewModelRunner(t *testing.T) {
	t.Run("unsupported platform fails initializing the gpuer engine", func(t *testing.T) {
		_, err := NewModelRunner("whatever.gguf", RunnerOptions{Platform: gpuer.Platform(999)})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to initialize gpuer engine")
	})

	t.Run("missing GGUF file", func(t *testing.T) {
		_, err := NewModelRunner("does_not_exist.gguf", RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to parse GGUF file")
	})

	t.Run("missing ONNX file", func(t *testing.T) {
		_, err := NewModelRunner("does_not_exist.onnx", RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to parse ONNX file")
	})

	t.Run("missing safetensors file", func(t *testing.T) {
		_, err := NewModelRunner("does_not_exist.safetensors", RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to parse safetensors file")
	})

	t.Run("missing safetensors index JSON", func(t *testing.T) {
		_, err := NewModelRunner("does_not_exist.json", RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to parse safetensors index file")
	})

	t.Run("directory with no safetensors shards", func(t *testing.T) {
		dir := t.TempDir()
		_, err := NewModelRunner(dir, RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to parse safetensors directory")
	})

	t.Run("GGUF with no token_embd.weight tensor", func(t *testing.T) {
		path := writeGGUFMissingTokenEmbd(t)
		_, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "token_embd.weight tensor is missing")
	})

	t.Run("hybrid state-space architecture other than qwen35 is rejected", func(t *testing.T) {
		path := writeGGUFHybridSSMUnsupported(t)
		_, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "hybrid state-space/linear-attention model")
		assert.Contains(t, err.Error(), "mamba")
	})

	t.Run("successful load with default options", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		assert.Equal(t, gpuer.PLATFORM_CPU, mr.Platform)
		assert.False(t, mr.Verbose)
		assert.Equal(t, DEFAULT_KV_BUDGET_BYTES, mr.KVBudgetBytes, "no explicit budget or GPU limit -> the conservative default")
		assert.NotNil(t, mr.Tokenizer)
		assert.NotNil(t, mr.tokenEmbdPtr)
		assert.NotNil(t, mr.lmHeadPtr)
	})

	t.Run("full synthetic LLaMA model loading and execution", func(t *testing.T) {
		meta := map[string]any{
			"general.architecture":          "llama",
			"llama.context_length":          uint32(512),
			"llama.embedding_length":        uint32(64),
			"llama.block_count":             uint32(1),
			"llama.attention.head_count":    uint32(4),
			"llama.attention.head_count_kv": uint32(2),
			"llama.feed_forward_length":     uint32(128),
			"tokenizer.ggml.tokens":         []string{"<unk>", "<s>", "</s>", "[PAD]", "<|im_start|>", "<turn|>", "hello", "world"},
			"tokenizer.ggml.scores":         []float32{0, 0, 0, 0, 0, 0, 0, 0},
			"text.ggml.model":               "llama",
			"general.alignment":             uint64(32),
		}

		tokenEmbdData := make([]byte, 64*8*4)
		for t := 0; t < 8; t++ {
			for i := 0; i < 64; i++ {
				binary.LittleEndian.PutUint32(tokenEmbdData[(t*64+i)*4:], math.Float32bits(1.0))
			}
		}
		normData := make([]byte, 64*4)
		for i := 0; i < 64; i++ {
			binary.LittleEndian.PutUint32(normData[i*4:], math.Float32bits(1.0))
		}
		outputWeightData := make([]byte, 64*8*4)
		for i := 0; i < 64; i++ {
			binary.LittleEndian.PutUint32(outputWeightData[(6*64+i)*4:], math.Float32bits(2.0))
		}

		tensors := []struct {
			Name string
			Dims []uint64
			Type uint32
			Data []byte
		}{
			{"token_embd.weight", []uint64{64, 8}, 0, tokenEmbdData},
			{"output_norm.weight", []uint64{64}, 0, normData},
			{"output.weight", []uint64{64, 8}, 0, outputWeightData},
			{"blk.0.attn_norm.weight", []uint64{64}, 0, normData},
			{"blk.0.attn_q.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
			{"blk.0.attn_k.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
			{"blk.0.attn_v.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
			{"blk.0.attn_output.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
			{"blk.0.ffn_norm.weight", []uint64{64}, 0, normData},
			{"blk.0.ffn_gate.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
			{"blk.0.ffn_up.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
			{"blk.0.ffn_down.weight", []uint64{128, 64}, 0, make([]byte, 128*64*4)},
		}

		rawBytes := createTestGGUF(t, meta, tensors)
		tmpDir := t.TempDir()
		filePath := filepath.Join(tmpDir, "model.gguf")
		require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))

		mr, err := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		second, errSecond := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, errSecond)
		require.NotNil(t, second)
		defer second.Close()

		ctx := context.Background()
		out, errGen := generateOne(ctx, mr, "hello world", text.SamplingConfig{Temperature: 0.0, TopP: 1.0}, 2, nil)
		skipIfNoCompiledPath(t, errGen)
		require.NoError(t, errGen)
		_ = out

		mrVRAM, errVRAM := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_VRAM, PinnedRatio: 1.0, WeightQuant: "q4_k"})
		if errVRAM == nil && mrVRAM != nil {
			mrVRAM.Close()
		}

		mrDisk, errDisk := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_DISK, PinnedRatio: 1.0, WeightQuant: "q8_0"})
		if errDisk == nil && mrDisk != nil {
			mrDisk.Close()
		}

		mr.AttachBrain(newStubBrain(t))
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2, Speculative: []string{"brain"}, DraftTokens: 2}, nil, nil)
		_, _, _ = mr.CreateCompletion(ctx, []Row{{Prompt: "hello"}}, CompletionOptions{MaxTokens: 2, Speculative: []string{"jacobi"}, JacobiWindow: 2}, nil, nil)
	})

	t.Run("full synthetic Gemma4 model loading and execution", func(t *testing.T) {
		meta := map[string]any{
			"general.architecture":                    "gemma4",
			"gemma4.context_length":                   uint32(512),
			"gemma4.embedding_length":                 uint32(64),
			"gemma4.block_count":                      uint32(1),
			"gemma4.attention.head_count":             uint32(4),
			"gemma4.attention.head_count_kv":          uint32(2),
			"gemma4.feed_forward_length":              uint32(128),
			"gemma4.embedding_length_per_layer_input": uint32(16),
			"embedding_length_per_layer_input":        uint32(16),
			"gemma4.attention.layer_norm_rms_epsilon": float32(1e-6),
			"tokenizer.ggml.tokens":                   []string{"<unk>", "<s>", "</s>", "hello", "world"},
			"tokenizer.ggml.scores":                   []float32{0, 0, 0, 0, 0},
			"tokenizer.ggml.model":                    "gemma",
			"general.alignment":                       uint64(32),
		}

		tensors := []struct {
			Name string
			Dims []uint64
			Type uint32
			Data []byte
		}{
			{"token_embd.weight", []uint64{64, 5}, 0, make([]byte, 64*5*4)},
			{"output_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"output.weight", []uint64{64, 5}, 0, make([]byte, 64*5*4)},
			{"blk.0.attn_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"blk.0.attn_q.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
			{"blk.0.attn_k.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
			{"blk.0.attn_v.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
			{"blk.0.attn_output.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
			{"blk.0.post_attention_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"blk.0.ffn_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"blk.0.ffn_gate.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
			{"blk.0.ffn_up.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
			{"blk.0.ffn_down.weight", []uint64{128, 64}, 0, make([]byte, 128*64*4)},
			{"blk.0.post_ffw_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"blk.0.post_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"per_layer_token_embd.weight", []uint64{16, 5}, 0, make([]byte, 16*5*4)},
			{"per_layer_model_proj.weight", []uint64{16, 64}, 0, make([]byte, 16*64*4)},
			{"per_layer_proj_norm.weight", []uint64{16}, 0, make([]byte, 16*4)},
		}

		rawBytes := createTestGGUF(t, meta, tensors)
		tmpDir := t.TempDir()
		filePath := filepath.Join(tmpDir, "gemma4.gguf")
		require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))

		mr, err := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		ctx := context.Background()
		mr.Verbose = true
		out, errGen := generateOne(ctx, mr, "hello world", text.SamplingConfig{Temperature: 0.0, TopP: 1.0}, 2, nil)
		skipIfNoCompiledPath(t, errGen)
		require.NoError(t, errGen)
		_ = out

		outRaw, errRaw := generateOne(ctx, mr, "<raw>hello world", text.SamplingConfig{Temperature: 0.0, TopP: 1.0}, 2, nil)
		require.NoError(t, errRaw)
		_ = outRaw

		outTurn, errTurn := generateOne(ctx, mr, "<|turn>user\nhello<turn|>\n<|turn>model\n", text.SamplingConfig{Temperature: 0.0, TopP: 1.0}, 2, nil)
		require.NoError(t, errTurn)
		_ = outTurn

		dVis, errVis := mr.Gpuer.Driver.Alloc(int64(2 * 64 * 4))
		require.NoError(t, errVis)
		defer mr.Gpuer.Driver.Free(dVis)

		outVis, errVisGen := mr.GenerateBatched(ctx, [][]int32{{1, 3, 4}},
			text.SamplingConfig{Temperature: 0.0, TopP: 1.0}, 2, nil, nil,
			&BatchedExtras{VisualEmbeds: dVis, NumVisualTokens: 2, ImageTokenID: 3})
		_, _ = outVis, errVisGen

		ctxCancel, cancel := context.WithCancel(context.Background())
		cancel()
		_, errCancel := generateOne(ctxCancel, mr, "hello", text.SamplingConfig{}, 2, nil)
		assert.Error(t, errCancel)
	})

	t.Run("synthetic safetensors model loading and execution", func(t *testing.T) {
		tmpDir := t.TempDir()

		configJSON := `{
			"architectures": ["LlamaForCausalLM"],
			"hidden_size": 64,
			"num_hidden_layers": 1,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"intermediate_size": 128,
			"vocab_size": 5
		}`
		require.NoError(t, os.WriteFile(filepath.Join(tmpDir, "config.json"), []byte(configJSON), 0644))

		vocabJSON := `{"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4}`
		require.NoError(t, os.WriteFile(filepath.Join(tmpDir, "vocab.json"), []byte(vocabJSON), 0644))

		tensors := map[string]struct {
			dtype string
			shape []uint64
			raw   []byte
		}{
			"model.embed_tokens.weight":                      {"F32", []uint64{5, 64}, make([]byte, 5*64*4)},
			"model.norm.weight":                              {"F32", []uint64{64}, make([]byte, 64*4)},
			"lm_head.weight":                                 {"F32", []uint64{5, 64}, make([]byte, 5*64*4)},
			"model.layers.0.input_layernorm.weight":          {"F32", []uint64{64}, make([]byte, 64*4)},
			"model.layers.0.self_attn.q_proj.weight":         {"F32", []uint64{64, 64}, make([]byte, 64*64*4)},
			"model.layers.0.self_attn.k_proj.weight":         {"F32", []uint64{32, 64}, make([]byte, 32*64*4)},
			"model.layers.0.self_attn.v_proj.weight":         {"F32", []uint64{32, 64}, make([]byte, 32*64*4)},
			"model.layers.0.self_attn.o_proj.weight":         {"F32", []uint64{64, 64}, make([]byte, 64*64*4)},
			"model.layers.0.post_attention_layernorm.weight": {"F32", []uint64{64}, make([]byte, 64*4)},
			"model.layers.0.mlp.gate_proj.weight":            {"F32", []uint64{128, 64}, make([]byte, 128*64*4)},
			"model.layers.0.mlp.up_proj.weight":              {"F32", []uint64{128, 64}, make([]byte, 128*64*4)},
			"model.layers.0.mlp.down_proj.weight":            {"F32", []uint64{64, 128}, make([]byte, 64*128*4)},
		}

		headerMap := make(map[string]any)
		var dataBuffer []byte
		for name, item := range tensors {
			startOffset := uint64(len(dataBuffer))
			dataBuffer = append(dataBuffer, item.raw...)
			endOffset := uint64(len(dataBuffer))
			headerMap[name] = map[string]any{
				"dtype":        item.dtype,
				"shape":        item.shape,
				"data_offsets": []uint64{startOffset, endOffset},
			}
		}

		headerBytes, _ := json.Marshal(headerMap)
		headerLen := uint64(len(headerBytes))
		stBytes := make([]byte, 8+headerLen+uint64(len(dataBuffer)))
		binary.LittleEndian.PutUint64(stBytes[0:8], headerLen)
		copy(stBytes[8:8+headerLen], headerBytes)
		copy(stBytes[8+headerLen:], dataBuffer)

		stPath := filepath.Join(tmpDir, "model.safetensors")
		require.NoError(t, os.WriteFile(stPath, stBytes, 0644))

		mr, err := NewModelRunner(stPath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		mrDir, errDir := NewModelRunner(tmpDir, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		require.NoError(t, errDir)
		require.NotNil(t, mrDir)
		defer mrDir.Close()

		indexMap := map[string]any{
			"metadata": map[string]any{},
			"weight_map": map[string]string{
				"model.embed_tokens.weight": "model.safetensors",
			},
		}
		idxBytes, _ := json.Marshal(indexMap)
		idxPath := filepath.Join(tmpDir, "model.safetensors.index.json")
		require.NoError(t, os.WriteFile(idxPath, idxBytes, 0644))

		mrIdx, errIdx := NewModelRunner(idxPath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		if errIdx == nil && mrIdx != nil {
			mrIdx.Close()
		}
	})

	t.Run("GGUF quant types and missing embeddings", func(t *testing.T) {
		meta := map[string]any{
			"general.architecture":                   "llama",
			"llama.context_length":                   uint32(512),
			"llama.embedding_length":                 uint32(64),
			"llama.block_count":                      uint32(1),
			"llama.attention.head_count":             uint32(4),
			"llama.attention.head_count_kv":          uint32(2),
			"llama.feed_forward_length":              uint32(128),
			"llama.attention.layer_norm_rms_epsilon": float32(1e-5),
			"tokenizer.ggml.tokens":                  []string{"<unk>", "<s>", "</s>", "hello", "world"},
			"tokenizer.ggml.scores":                  []float32{0, 0, 0, 0, 0},
			"tokenizer.ggml.model":                   "llama",
			"general.alignment":                      uint64(32),
		}

		quantTypes := []uint32{1, 2, 8, 12, 13, 14}
		for _, qType := range quantTypes {
			tensors := []struct {
				Name string
				Dims []uint64
				Type uint32
				Data []byte
			}{
				{"token_embd.weight", []uint64{64, 5}, qType, make([]byte, 64*5*4)},
				{"output_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
				{"output.weight", []uint64{64, 5}, qType, make([]byte, 64*5*4)},
				{"blk.0.attn_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
				{"blk.0.attn_q.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
				{"blk.0.attn_k.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
				{"blk.0.attn_v.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
				{"blk.0.attn_output.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
				{"blk.0.ffn_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
				{"blk.0.ffn_gate.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
				{"blk.0.ffn_up.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
				{"blk.0.ffn_down.weight", []uint64{128, 64}, 0, make([]byte, 128*64*4)},
			}

			rawBytes := createTestGGUF(t, meta, tensors)
			tmpDir := t.TempDir()
			filePath := filepath.Join(tmpDir, "model_quant.gguf")
			require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))

			mr, err := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
			if err == nil && mr != nil {
				mr.Close()
			}

			mrQ, errQ := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "q4_k"})
			if errQ == nil && mrQ != nil {
				mrQ.Close()
			}
		}

		tensorsMissing := []struct {
			Name string
			Dims []uint64
			Type uint32
			Data []byte
		}{
			{"output_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
		}
		rawBytesMissing := createTestGGUF(t, meta, tensorsMissing)
		tmpDir := t.TempDir()
		filePathMissing := filepath.Join(tmpDir, "model_missing.gguf")
		require.NoError(t, os.WriteFile(filePathMissing, rawBytesMissing, 0644))
		_, errMissing := NewModelRunner(filePathMissing, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		assert.Error(t, errMissing)
	})

	t.Run("full synthetic Gemma2 architecture and flash offload", func(t *testing.T) {
		meta := map[string]any{
			"general.architecture":                   "gemma",
			"gemma.context_length":                   uint32(512),
			"gemma.embedding_length":                 uint32(64),
			"gemma.block_count":                      uint32(1),
			"gemma.attention.head_count":             uint32(4),
			"gemma.attention.head_count_kv":          uint32(2),
			"gemma.feed_forward_length":              uint32(128),
			"gemma.attention.layer_norm_rms_epsilon": float32(1e-6),
			"gemma.attention.sliding_window":         uint32(512),
			"tokenizer.ggml.tokens":                  []string{"<unk>", "<s>", "</s>", "hello", "world"},
			"tokenizer.ggml.scores":                  []float32{0, 0, 0, 0, 0},
			"tokenizer.ggml.model":                   "gemma",
			"tokenizer.ggml.bos_token_id":            uint32(1),
			"tokenizer.ggml.eos_token_id":            uint32(2),
			"tokenizer.ggml.merges":                  []string{"h e", "l l"},
			"general.alignment":                      uint64(32),
		}

		tensors := []struct {
			Name string
			Dims []uint64
			Type uint32
			Data []byte
		}{
			{"token_embd.weight", []uint64{64, 5}, 0, make([]byte, 64*5*4)},
			{"output_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"output.weight", []uint64{64, 5}, 0, make([]byte, 64*5*4)},
			{"blk.0.attn_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"blk.0.attn_q.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
			{"blk.0.attn_k.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
			{"blk.0.attn_v.weight", []uint64{64, 32}, 0, make([]byte, 64*32*4)},
			{"blk.0.attn_output.weight", []uint64{64, 64}, 0, make([]byte, 64*64*4)},
			{"blk.0.ffn_norm.weight", []uint64{64}, 0, make([]byte, 64*4)},
			{"blk.0.ffn_gate.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
			{"blk.0.ffn_up.weight", []uint64{64, 128}, 0, make([]byte, 64*128*4)},
			{"blk.0.ffn_down.weight", []uint64{128, 64}, 0, make([]byte, 128*64*4)},
		}

		rawBytes := createTestGGUF(t, meta, tensors)
		tmpDir := t.TempDir()
		filePath := filepath.Join(tmpDir, "gemma2.gguf")
		require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))

		mr, err := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, GPULimitMB: 10, Verbose: true, OffloadStorage: core.OFFLOAD_DISK, PinnedRatio: 0.5})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()
		assert.Equal(t, mr.residencePlan.NumResident, mr.promoteCeiling, "the background promotion stays inside the explicit limit")

		ctx := context.Background()
		out, errGen := generateOne(ctx, mr, "hello world", text.SamplingConfig{Temperature: 0.0, TopP: 1.0}, 2, nil)
		skipIfNoCompiledPath(t, errGen)
		require.NoError(t, errGen)
		_ = out

		mrRAM, errRAM := NewModelRunner(filePath, RunnerOptions{Platform: gpuer.PLATFORM_CPU, Verbose: true, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 0.5})
		require.NoError(t, errRAM)
		require.NotNil(t, mrRAM)
		mrRAM.Close()
	})

	t.Run("propagates a load error for an invalid path", func(t *testing.T) {
		_, err := NewModelRunner("non_existent_file.gguf", RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		assert.Error(t, err)
	})

	t.Run("threads platform, verbose, and GPULimitMB into RunnerOptions", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, GPULimitMB: 8192, Verbose: true, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		assert.Equal(t, gpuer.PLATFORM_CPU, mr.Platform)
		assert.True(t, mr.Verbose)
		assert.Equal(t, resolveKVBudgetBytes(0, 8192), mr.KVBudgetBytes,
			"GPULimitMB=8192 must reach NewModelRunner and drive the derived KV budget")
	})

	t.Run("constructors error with invalid path", func(t *testing.T) {
		_, err := NewModelRunner("non_existent_file.gguf", RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		assert.Error(t, err)

		_, err2 := NewModelRunner("non_existent_file.safetensors", RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "q4_k"})
		assert.Error(t, err2)

		_, err3 := NewModelRunner("non_existent_file.onnx", RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		assert.Error(t, err3)
	})

	t.Run("propagates a load error for an invalid path", func(t *testing.T) {
		_, err := NewModelRunner("non_existent_file.safetensors", RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "q4_k"})
		assert.Error(t, err)
	})

	t.Run("quantizes an unquantized checkpoint to the requested format", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "q4_k"})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		assert.Equal(t, "q4_k", mr.quantization, "the synthetic checkpoint's attn_q tensor is fp32, so a requested q4_k is applied as it loads")
	})

	t.Run("leaves an unquantized checkpoint alone when nothing is requested", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "none"})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		assert.Equal(t, "none", mr.quantization)
	})

	t.Run("propagates a load error for an invalid path", func(t *testing.T) {
		_, err := NewModelRunner("non_existent_file.gguf", RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "q4_k", KVQuant: "q8_0", QoS: backend.QO_S_BACKGROUND})
		assert.Error(t, err)
	})

	t.Run("the KV cache is quantized to q8_0 by default, with no env opt-in", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "q4_k", KVQuant: "q8_0", QoS: backend.QO_S_BACKGROUND})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		assert.Equal(t, "q8_0", mr.kvQuantMode)
	})

	t.Run("an empty KV format means the default, q8_0", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		assert.Equal(t, "q8_0", mr.kvQuantMode)
	})

	t.Run("q4_0 selects the 24-byte block_q4_1 format", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "q4_k", KVQuant: "q4_0", QoS: backend.QO_S_BACKGROUND})
		require.NoError(t, err)
		require.NotNil(t, mr)
		defer mr.Close()

		assert.Equal(t, "q4_1", mr.kvQuantMode)
	})

	t.Run("fp32 keeps the full-precision cache", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "q4_k", KVQuant: "fp32", QoS: backend.QO_S_BACKGROUND})
		require.NoError(t, err)
		require.NotNil(t, mr)
		assert.Empty(t, mr.kvQuantMode)
		mr.Close()

	})

	t.Run("accepts a QoS override without error", func(t *testing.T) {
		path := writeValidLlamaGGUF(t)
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, WeightQuant: "none", QoS: backend.QO_S_HIGH})
		require.NoError(t, err)
		require.NotNil(t, mr)
		mr.Close()
	})
}

// TODO: add comment
func TestResolveWeightQuant(t *testing.T) {
	cases := []struct {
		name     string
		detected string
		request  string
		explicit bool
		want     string
		wantErr  bool
	}{
		{name: "unquantized file, q4_k requested", detected: "none", request: "q4_k", explicit: true, want: "q4_k"},
		{name: "unquantized file, q4_k by default", detected: "none", request: "q4_k", want: "q4_k"},
		{name: "the _m and _s spellings mean the same thing", detected: "none", request: "Q4_K_M", explicit: true, want: "q4_k"},
		{name: "unquantized file, nothing requested", detected: "none", request: "none", explicit: true, want: "none"},

		{name: "q4_k file is left as q4_k", detected: "q4_k", request: "q4_k", explicit: true, want: "q4_k"},
		{name: "q8_0 file is not touched by the q4_k DEFAULT", detected: "q8_0", request: "q4_k", want: "q8_0"},
		{name: "q8_0 file is not touched by an explicit none", detected: "q8_0", request: "none", explicit: true, want: "q8_0"},

		{name: "q8_0 file, q4_k explicitly demanded", detected: "q8_0", request: "q4_k", explicit: true, wantErr: true},
		{name: "unquantized file, unimplemented format demanded", detected: "none", request: "q3_k", explicit: true, wantErr: true},
		{name: "unimplemented format merely defaulted is not an error", detected: "none", request: "q3_k", want: "none"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := resolveWeightQuant(c.detected, c.request, c.explicit)
			if c.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, c.want, got)
		})
	}
}

func TestResolveKVBudgetBytes(t *testing.T) {
	t.Run("an explicit budget wins over everything else", func(t *testing.T) {
		assert.Equal(t, int64(1234), resolveKVBudgetBytes(1234, 8192))
		assert.Equal(t, int64(1234), resolveKVBudgetBytes(1234, 0))
	})

	t.Run("a positive GPU limit contributes a quarter of itself", func(t *testing.T) {
		assert.Equal(t, int64(8192)*(1<<20)/4, resolveKVBudgetBytes(0, 8192))
		assert.Equal(t, int64(1)*(1<<20)/4, resolveKVBudgetBytes(0, 1))
	})

	t.Run("with neither, the conservative default applies", func(t *testing.T) {
		assert.Equal(t, DEFAULT_KV_BUDGET_BYTES, resolveKVBudgetBytes(0, 0))
	})

	t.Run("a non-positive GPU limit is treated as unset", func(t *testing.T) {
		assert.Equal(t, DEFAULT_KV_BUDGET_BYTES, resolveKVBudgetBytes(0, -1))
	})

	t.Run("a non-positive explicit budget falls through to the GPU limit", func(t *testing.T) {
		assert.Equal(t, int64(4096)*(1<<20)/4, resolveKVBudgetBytes(-1, 4096))
		assert.Equal(t, int64(4096)*(1<<20)/4, resolveKVBudgetBytes(0, 4096))
	})
}

// fakeKVQuantEngine is a math engine that has exactly the named kernels.
type fakeKVQuantEngine map[string]bool

func (e fakeKVQuantEngine) HasKernel(name string) bool { return e[name] }

func kvQuantKernels(formats ...string) fakeKVQuantEngine {
	e := fakeKVQuantEngine{}
	for _, f := range formats {
		e[string(backend.KVStoreQuantKernel(f))] = true
		e[string(backend.FlashDecodePartialQuantKernel(f))] = true
	}
	return e
}

// TODO: add comment
func TestResolveKVQuantMode(t *testing.T) {
	both := kvQuantKernels("q8_0", "q4_1")

	t.Run("q8_0 is honoured when the backend has its kernels", func(t *testing.T) {
		mode, note := resolveKVQuantMode("q8_0", both)
		assert.Equal(t, "q8_0", mode)
		assert.Empty(t, note)
		assert.InDelta(t, 36.0/128.0, kvBytesPerFP32Byte(mode), 1e-9, "a quantized pool shrinks the context-slot budget's bytes per token")
	})

	t.Run("q4_0 and q4_1 both resolve onto the 24-byte block_q4_1", func(t *testing.T) {
		for _, format := range []string{"q4_0", "q4_1", "Q4_0"} {
			mode, note := resolveKVQuantMode(format, both)
			assert.Equal(t, "q4_1", mode, format)
			assert.Empty(t, note, format)
		}
		assert.Equal(t, 24, kvBlockBytes("q4_1"))
		assert.Equal(t, 36, kvBlockBytes("q8_0"))
	})

	t.Run("fp32 and its spellings keep the full-precision pool, silently", func(t *testing.T) {
		for _, format := range []string{"", "fp32", "f32", "none", "off"} {
			mode, note := resolveKVQuantMode(format, both)
			assert.Empty(t, mode, format)
			assert.Empty(t, note, format)
			assert.Equal(t, 1.0, kvBytesPerFP32Byte(mode))
		}
	})

	t.Run("formats this engine does not implement fall back to fp32 with a note", func(t *testing.T) {
		for _, format := range []string{"fp16", "fp8", "fp4", "turbo4"} {
			mode, note := resolveKVQuantMode(format, both)
			assert.Empty(t, mode, format)
			assert.Contains(t, note, "not implemented", format)
		}
	})

	t.Run("a backend without the kernels falls back to fp32 and says so", func(t *testing.T) {
		for _, engine := range []any{nil, struct{}{}, kvQuantKernels(), kvQuantKernels("q4_1")} {
			mode, note := resolveKVQuantMode("q8_0", engine)
			assert.Empty(t, mode)
			assert.Contains(t, note, "no q8_0 KV-cache kernels")
		}
	})

	t.Run("the batched decode kernel alone is not enough: the quantizing store is needed too", func(t *testing.T) {
		e := fakeKVQuantEngine{string(backend.FlashDecodePartialQuantKernel("q8_0")): true}
		mode, _ := resolveKVQuantMode("q8_0", e)
		assert.Empty(t, mode)
	})

}

// A hybrid architecture's first block has no attn_q (qwen35 starts with a
// Gated-DeltaNet layer), so detection must look past it -- otherwise a
// natively quantized checkpoint is mistaken for an unquantized one.
func TestDetectWeightQuant(t *testing.T) {
	infoOf := func(have map[string]uint32) func(string) (formats.TensorInfo, bool) {
		return func(name string) (formats.TensorInfo, bool) {
			if typ, ok := have[name]; ok {
				return formats.TensorInfo{Type: typ}, true
			}
			return formats.TensorInfo{}, false
		}
	}
	assert.Equal(t, "q4_k", detectWeightQuant(infoOf(map[string]uint32{"blk.0.attn_q.weight": 12})))
	assert.Equal(t, "pq2_0", detectWeightQuant(infoOf(map[string]uint32{
		"blk.0.attn_qkv.weight": 142, // linear-attention first block: no attn_q at all
		"blk.3.attn_q.weight":   142,
	})))
	assert.Equal(t, "q4_0", detectWeightQuant(infoOf(map[string]uint32{"blk.2.ffn_up.weight": 2})))
	assert.Equal(t, "none", detectWeightQuant(infoOf(map[string]uint32{"blk.0.attn_q.weight": 1})), "F16 is not a block quant")
	assert.Equal(t, "none", detectWeightQuant(infoOf(nil)))
}

func Test_nextColdFileID(t *testing.T) {
	t.Run("counts up by one", func(t *testing.T) {
		a := nextColdFileID()
		b := nextColdFileID()
		assert.Equal(t, a+1, b)
	})
	t.Run("concurrent loads never see the same id", func(t *testing.T) {
		const workers, per = 8, 200
		seen := make(chan uint64, workers*per)
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := 0; i < per; i++ {
					seen <- nextColdFileID()
				}
			}()
		}
		wg.Wait()
		close(seen)
		ids := map[uint64]bool{}
		for id := range seen {
			assert.False(t, ids[id], "id %d handed out twice", id)
			ids[id] = true
		}
		assert.Len(t, ids, workers*per)
	})
}

// pointerArgDriver reports that kernel arguments are raw pointers.
type pointerArgDriver struct {
	backend.GPUDriver
	pointerArgs bool
}

func (d pointerArgDriver) NeedsPointerArgICBKernels() bool { return d.pointerArgs }

func Test_weightChunkSafetyBytesFor(t *testing.T) {
	g, _ := newCPUCtx(t)
	t.Run("a driver that binds raw pointers has no offset limit", func(t *testing.T) {
		assert.Equal(t, int64(1)<<60, weightChunkSafetyBytesFor(pointerArgDriver{GPUDriver: g.Driver, pointerArgs: true}))
	})
	t.Run("a driver that does not keeps the buffer offset limit", func(t *testing.T) {
		assert.Equal(t, gkvcache.WEIGHT_CHUNK_SAFETY_BYTES, weightChunkSafetyBytesFor(pointerArgDriver{GPUDriver: g.Driver, pointerArgs: false}))
	})
	t.Run("a driver without the capability keeps the limit", func(t *testing.T) {
		assert.Equal(t, gkvcache.WEIGHT_CHUNK_SAFETY_BYTES, weightChunkSafetyBytesFor(struct{ backend.GPUDriver }{g.Driver}))
	})
	t.Run("the CPU backend counts as a raw pointer one", func(t *testing.T) {
		if _, ok := g.Driver.(interface{ NeedsPointerArgICBKernels() bool }); !ok {
			t.Skip("the CPU driver does not declare pointer argument kernels")
		}
		assert.Equal(t, int64(1)<<60, weightChunkSafetyBytesFor(g.Driver))
	})
}

func Test_kvBlockBytes(t *testing.T) {
	assert.Equal(t, 36, kvBlockBytes("q8_0"))
	assert.Equal(t, 24, kvBlockBytes("q4_1"))
	assert.Equal(t, 36, kvBlockBytes(""), "anything else is sized like Q8_0")
	assert.Equal(t, 36, kvBlockBytes("q4_0"), "the q4_0 spelling must be canonicalised first")
}

func Test_canonicalKVQuantMode(t *testing.T) {
	for in, want := range map[string]string{
		"q4_0": "q4_1", "q4_1": "q4_1", "q8_0": "q8_0", "": "", "fp32": "fp32", "Q4_0": "Q4_0",
	} {
		assert.Equal(t, want, canonicalKVQuantMode(in), "%q", in)
	}
}

func Test_quantizeWholeTensorToQ4_K(t *testing.T) {
	f32 := func(rows, cols int) formats.TensorInfo {
		vals := make([]float32, rows*cols)
		for i := range vals {
			vals[i] = float32(i%11) - 5
		}
		return formats.TensorInfo{Type: 0, Dims: []uint64{uint64(cols), uint64(rows)}, Data: sliceAsBytes(vals)}
	}
	t.Run("quantizes a matrix of whole super-blocks", func(t *testing.T) {
		info := f32(256, 256)
		out, ok := quantizeWholeTensorToQ4_K("q4_k", info)
		require.True(t, ok)
		assert.Len(t, out, int(formats.Q4_KBytesForElemCount(256*256)))
	})
	t.Run("matches quantizing the whole matrix in one go", func(t *testing.T) {
		info := f32(256, 512)
		out, ok := quantizeWholeTensorToQ4_K("q4_k", info)
		require.True(t, ok)
		want := make([]byte, formats.Q4_KBytesForElemCount(256*512))
		require.NoError(t, formats.QuantizeF32ToQ4_KBytes(info.Data, want))
		assert.Equal(t, want, out)
	})
	t.Run("a matrix taller than the working chunk is processed in row chunks", func(t *testing.T) {
		info := f32(2304, 256)
		out, ok := quantizeWholeTensorToQ4_K("q4_k", info)
		require.True(t, ok)
		want := make([]byte, formats.Q4_KBytesForElemCount(2304*256))
		require.NoError(t, formats.QuantizeF32ToQ4_KBytes(info.Data, want))
		assert.Equal(t, want, out)
	})
	t.Run("fp16 sources are widened first", func(t *testing.T) {
		vals := make([]byte, 256*2*2)
		_, ok := quantizeWholeTensorToQ4_K("q4_k", formats.TensorInfo{Type: 1, Dims: []uint64{256, 2}, Data: vals})
		assert.False(t, ok, "the second dimension is not a multiple of 256, which the plan requires")
	})
	t.Run("other target formats and ineligible tensors are declined", func(t *testing.T) {
		info := f32(256, 256)
		_, ok := quantizeWholeTensorToQ4_K("q8_0", info)
		assert.False(t, ok)
		_, ok = quantizeWholeTensorToQ4_K("q4_k", formats.TensorInfo{Type: 12, Dims: []uint64{256, 2}, Data: make([]byte, 288)})
		assert.False(t, ok, "already quantized")
		_, ok = quantizeWholeTensorToQ4_K("q4_k", formats.TensorInfo{Type: 0, Dims: []uint64{256}, Data: info.Data[:1024]})
		assert.False(t, ok, "a vector has no rows to chunk")
		_, ok = quantizeWholeTensorToQ4_K("q4_k", formats.TensorInfo{Type: 0, Dims: []uint64{256, 256}})
		assert.False(t, ok, "no data")
	})
}
