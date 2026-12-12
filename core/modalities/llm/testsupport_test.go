package llm

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	fmocks "github.com/siherrmann/modelrunner/core/formats/mocks"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

// hybridSeeds are seeds of llmtest.WriteTinyQwen35GGUF whose answers are long and varied
// enough that a wrong recurrent state shows.
var hybridSeeds = []int64{2, 6, 12}

func loadTinyHybrid(t *testing.T, seed int64, o RunnerOptions) *ModelRunner {
	t.Helper()
	o.Platform = gpuer.PLATFORM_CPU
	o.KVBudgetBytes = 256 << 20
	return loadMultiLayer(t, llmtest.WriteTinyQwen35GGUF(t, 4, seed), o)
}

// TODO: add comment
func skipIfNoCompiledPath(t *testing.T, err error) {
	t.Helper()
	if errors.Is(err, backend.ErrBatchUnsupported) {
		t.Skipf("backend has no compiled-replay primitive, so generation cannot execute: %v", err)
	}
}

// cachePair loads the same random-weight model twice: once with prefix caching
// and once without. Whatever sequence of calls is made on both, their outputs
// must be identical -- the cache may only change how much is prefilled.
type cachePair struct {
	t             *testing.T
	cached, plain *ModelRunner
}

func newCachePair(t *testing.T, kvQuant string, regions int) *cachePair {
	t.Helper()
	path := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
	opts := RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: kvQuant, KVBudgetBytes: 256 << 20}
	plain := loadMultiLayer(t, path, opts)
	opts.KVCacheSeqs = regions
	return &cachePair{t: t, cached: loadMultiLayer(t, path, opts), plain: plain}
}

// run makes one call on both runners and checks they agree; it returns the
// cached run's stats.
func (p *cachePair) run(prompts ...[]int32) BatchedStats {
	p.t.Helper()
	cfg := text.SamplingConfig{Temperature: 0.0, TopP: 1.0}
	var sc, sp BatchedStats
	got, err := p.cached.GenerateBatched(context.Background(), prompts, cfg, 12, nil, &sc, nil)
	require.NoError(p.t, err)
	want, err := p.plain.GenerateBatched(context.Background(), prompts, cfg, 12, nil, &sp, nil)
	require.NoError(p.t, err)
	require.Equal(p.t, want, got, "the cache must not change the output")
	require.Zero(p.t, sp.CachedTokens, "the plain runner never reuses anything")
	return sc
}

// tokens makes a deterministic pseudo-random prompt of n tokens from the 8-token
// test vocabulary, different for each seed.
func tokens(seed, n int) []int32 {
	out := make([]int32, n)
	x := uint32(seed*2654435761 + 12345)
	for i := range out {
		x = x*1664525 + 1013904223
		out[i] = int32(x>>16) % 8
	}
	return out
}

func extend(p []int32, more ...int32) []int32 {
	return append(append([]int32{}, p...), more...)
}

// extractorMock is a mockery mock of formats.LayerWeightExtractor serving the
// given model config and tensors: GetTensorInfo looks tensors up by name,
// ExtractLayerWeights returns the data of all of them.
func extractorMock(t *testing.T, cfg formats.ModelConfig, tensors map[string]formats.TensorInfo) *fmocks.MockLayerWeightExtractor {
	t.Helper()
	ext := fmocks.NewMockLayerWeightExtractor(t)
	ext.EXPECT().GetModelConfig().Return(cfg).Maybe()
	ext.EXPECT().GetTensorInfo(mock.Anything).RunAndReturn(func(name string) (formats.TensorInfo, bool) {
		info, ok := tensors[name]
		return info, ok
	}).Maybe()
	ext.EXPECT().ExtractLayerWeights(mock.Anything).RunAndReturn(func(int) (map[string][]byte, error) {
		res := make(map[string][]byte, len(tensors))
		for k, v := range tensors {
			res[k] = v.Data
		}
		return res, nil
	}).Maybe()
	ext.EXPECT().GetNonLayerWeights().Return(nil, nil).Maybe()
	return ext
}

// extractorSpec describes a checkpoint (model config and tensors) a test wants an
// extractor mock for; mock builds the mockery mock serving it.
type extractorSpec struct {
	cfg     formats.ModelConfig
	tensors map[string]formats.TensorInfo
}

func (s *extractorSpec) mock(t *testing.T) *fmocks.MockLayerWeightExtractor {
	t.Helper()
	return extractorMock(t, s.cfg, s.tensors)
}

// generateOne runs prompt as a batch of one through CreateCompletion and streams
// the text to onToken (may be nil).
func generateOne(ctx context.Context, mr *ModelRunner, prompt string, config text.SamplingConfig, maxTokens int, onToken func(string)) (string, error) {
	var cb func(int, string)
	if onToken != nil {
		cb = func(_ int, s string) { onToken(s) }
	}
	outs, _, err := mr.CreateCompletion(ctx, []Row{{Prompt: prompt}}, CompletionOptions{Config: config, MaxTokens: maxTokens}, cb, nil)
	if err != nil {
		return "", err
	}
	return outs[0], nil
}

// gemma4LayerIsSWA is the sliding-window flag of n Gemma-4 layers where every
// period-th layer attends globally: period 6 on E4B, 5 on E2B.
func gemma4LayerIsSWA(n, period int) []bool {
	out := make([]bool, n)
	for i := range out {
		out[i] = (i+1)%period != 0
	}
	return out
}

// fakeQwen4Checkpoint is an in-memory Qwen4 checkpoint: fp32 tensors by name, every value distinct.
type fakeQwen4Checkpoint struct {
	cfg     formats.ModelConfig
	tensors map[string]formats.TensorInfo
}

// tinyQwen4Config is a Qwen4 of two layers (linear, then full attention, PLE on layer 0) small enough to pack in a test.
func tinyQwen4Config() formats.ModelConfig {
	return formats.ModelConfig{
		EmbeddingDim: 32, HeadCount: 2, KVHeadCount: 1, HeadDim: 32, BlockCount: 2, RMSNormEPS: 1e-6, RopeTheta: 1e7,
		SSMTimeStepRank: 2, SSMGroupCount: 1, SSMStateSize: 32, SSMConvKernel: 4,
		RoutedExperts: 2, RoutedExpertsUsed: 1, RoutedExpertFF: 32, SharedExpertFF: 32,
		LayerIsLinearAttn: []bool{true, false}, LayerRotaryDims: []uint32{16, 16},
		Qwen4: &formats.Qwen4Config{HCCount: 2, HCLowRank: 4, PLELayers: []int{0}, PLEEmbedDim: 16, PLEConvKernel: 2,
			NgramSize: 2, IndexerHeads: 2, IndexerHeadDim: 32, IndexerBudget: 16, IndexerCompress: 4},
	}
}

// newFakeQwen4Checkpoint holds every tensor tinyQwen4Config's layers read.
func newFakeQwen4Checkpoint() *fakeQwen4Checkpoint {
	cfg := tinyQwen4Config()
	f := &fakeQwen4Checkpoint{cfg: cfg, tensors: map[string]formats.TensorInfo{}}
	q := cfg.Qwen4
	H, S, lr := 32, q.HCCount, q.HCLowRank
	HS := H * S
	mixer := func(p string, inject bool) {
		f.put(p+".hc_norm.weight", HS)
		f.put(p+".input_mix_weight_down.weight", lr*HS)
		f.put(p+".input_mix_weight_up.weight", HS*lr)
		if inject {
			f.put(p+".block_inject_weight.weight", S*HS)
		}
	}
	n := func(l int, s string) string { return qwen4LayerName(l, s) }
	for _, s := range []string{"key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"} {
		size := map[string]int{"key_proj": HS * 16, "value_proj": H * 16, "conv1d": HS * 2}[s]
		f.put(n(0, "ple."+s+".weight"), max(size, HS))
	}
	convDim, valDim := 2*32+2*32, 2*32
	for name, size := range map[string]int{
		"in_proj_qkv.weight": convDim * H, "in_proj_z.weight": valDim * H, "in_proj_b.weight": 2 * H, "in_proj_a.weight": 2 * H,
		"conv1d.weight": convDim * 4, "A_log": 2, "dt_bias": 2, "norm.weight": 32, "out_proj.weight": H * valDim,
	} {
		f.put(n(0, "linear_attn."+name), size)
	}
	for name, size := range map[string]int{
		"q_proj.weight": 2 * 2 * 32 * H, "k_proj.weight": 32 * H, "v_proj.weight": 32 * H, "o_proj.weight": H * 2 * 32,
		"q_norm.weight": 32, "k_norm.weight": 32, "indexer.index_qk_proj.weight": 3 * 32 * H,
		"indexer.q_layernorm.weight": 32, "indexer.k_layernorm.weight": 32,
	} {
		f.put(n(1, "self_attn."+name), size)
	}
	for l := 0; l < 2; l++ {
		mixer(n(l, "attn_hyper_connection"), true)
		mixer(n(l, "mlp_hyper_connection"), true)
		f.put(n(l, "mlp.gate.weight"), 2*H)
		f.put(n(l, "mlp.shared_expert.gate_proj.weight"), 32*H)
		f.put(n(l, "mlp.shared_expert.up_proj.weight"), 32*H)
		f.put(n(l, "mlp.shared_expert.down_proj.weight"), H*32)
		f.put(n(l, "mlp.shared_expert_gate.weight"), H)
		for e := 0; e < 2; e++ {
			for _, p := range []string{"gate_proj", "up_proj", "down_proj"} {
				f.put(qwen4ExpertName(l, e, p), 32*H)
			}
		}
	}
	mixer(qwen4Prefix+"hyper_connection_mixer", false)
	return f
}

// put adds an fp32 tensor of n values, each its index scaled into [-1, 1) and offset by the tensor count.
func (f *fakeQwen4Checkpoint) put(name string, n int) {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32((i+len(f.tensors))%97)/48 - 1
	}
	data := formats.Float32SliceToBytes(v)
	f.tensors[name] = formats.TensorInfo{Name: name, Dims: []uint64{uint64(n)}, Data: data, SizeInBytes: uint64(len(data))}
}

// values is the fp32 content of tensor name.
func (f *fakeQwen4Checkpoint) values(name string) []float32 {
	d := f.tensors[name].Data
	out := make([]float32, len(d)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(d[4*i:]))
	}
	return out
}

// GetModelConfig is the tiny config.
func (f *fakeQwen4Checkpoint) GetModelConfig() formats.ModelConfig { return f.cfg }

// ExtractLayerWeights is not read by the Qwen4 loaders.
func (f *fakeQwen4Checkpoint) ExtractLayerWeights(int) (map[string][]byte, error) { return nil, nil }

// GetNonLayerWeights is not read by the Qwen4 loaders.
func (f *fakeQwen4Checkpoint) GetNonLayerWeights() (map[string][]byte, error) { return nil, nil }

// GetTensorInfo is the tensor of that name.
func (f *fakeQwen4Checkpoint) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	t, ok := f.tensors[name]
	return t, ok
}

// setForTest sets the package variable *p to v for the calling test and restores it at its end.
func setForTest[T any](t *testing.T, p *T, v T) {
	t.Helper()
	old := *p
	*p = v
	t.Cleanup(func() { *p = old })
}

// attnTestModel is the checkpoint of the attention measurement tests; it skips the calling test unless CODER_E2E=1 and the
// checkpoint is in .cache.
func attnTestModel(t *testing.T) string {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint on the real backend: set CODER_E2E=1")
	}
	path := filepath.Join("..", "..", "..", ".cache", "gemma-4-E4B-it-Q4_K_M.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skip("gemma-4-E4B-it-Q4_K_M.gguf not in .cache")
	}
	return path
}

// attnTestText is the text the attention measurement tests cut their blocks from: the repository's README.
func attnTestText(t *testing.T) string {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "..", "..", "README.md"))
	require.NoError(t, err)
	return string(src)
}
