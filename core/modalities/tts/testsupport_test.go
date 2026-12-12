package tts

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// The staged Kyutai Pocket TTS checkpoint follows this repo's convention
// that model files are put in .cache by hand. Reference-dump tests skip
// when it is absent; everything else in this package runs hermetically on
// the CPU platform against a tiny synthetic checkpoint built below.

// tinyConfig is a miniature Pocket TTS architecture that satisfies every
// structural invariant of the real one (12.5 Hz latents, SEANet hop =
// samples per frame, dModel divisible by heads, ...) so the whole
// pipeline can be executed on the CPU in milliseconds.
func tinyConfig() Config {
	return Config{
		DModel: 8, NumHeads: 2, NumLayers: 2, FFDim: 16, MaxPeriod: 10000,
		VocabSize: tinyVocabSize, LatentDim: 4, FlowDim: 8, FlowDepth: 2,
		TimeConds: 2, FreqEmbDim: 4,

		SampleRate: 100, FrameRate: 12.5, UpsampleStride: 2,
		CodecDim: 8, CodecFilters: 2, CodecRatios: []int{2, 2},
		CodecKernel: 3, CodecLastKern: 3, CodecResKernel: 3, CodecResLayers: 1,
		CodecDilBase: 2, CodecCompress: 2, CodecChannels: 1,

		MimiDModel: 8, MimiHeads: 2, MimiLayers: 2, MimiFF: 16,
		MimiContext: 6, MimiLayerScale: 0.1,

		DefaultTemperature: 0.3, EOSThreshold: -4.0, MaxTokensPerChunk: 6,
	}
}

// newTestContextOn builds a GPUContext on the given platform.
func newTestContextOn(t *testing.T, platform gpuer.Platform) (core.GPUContext, func()) {
	t.Helper()
	g, err := gpuer.New(platform)
	if err != nil {
		t.Skipf("skipping: no GPU available (%v)", err)
	}
	stream, err := g.Driver.CreateStream()
	require.NoError(t, err)
	pool := gkvcache.NewBufferPool(g.Driver)
	ctx := core.GPUContext{
		Driver:     g.Driver,
		Stream:     stream,
		BufferPool: pool,
		Weights:    &core.ModelLoader{Base: &core.BaseModelRunner{Gpuer: g}},
	}
	return ctx, func() {
		pool.Clear()
		_ = g.Driver.DestroyStream(stream)
		g.Close()
	}
}

// newTTSTestContext (CODER_E2E=1 only) is the real-hardware context used by the reference
// dump tests (which skip when no checkpoint is staged).
func newTTSTestContext(t *testing.T) (core.GPUContext, func()) {
	requireE2E(t)
	t.Helper()
	return newTestContextOn(t, gpuer.PLATFORM_AUTO)
}

// newCPUContext is the hermetic context every unit test runs on.
func newCPUContext(t *testing.T) core.GPUContext {
	t.Helper()
	ctx, cleanup := newTestContextOn(t, gpuer.PLATFORM_CPU)
	t.Cleanup(cleanup)
	return ctx
}

func maxAbsDiff(a []float32, b []float32) (float64, int) {
	worst, at := 0.0, 0
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if d := math.Abs(float64(a[i]) - float64(b[i])); d > worst {
			worst, at = d, i
		}
	}
	return worst, at
}

func absMax(v []float32) float64 {
	m := 0.0
	for _, x := range v {
		if f := math.Abs(float64(x)); f > m {
			m = f
		}
	}
	return m
}

func readDeviceFloats(t *testing.T, ctx core.GPUContext, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	buf := make([]byte, n*4)
	require.NoError(t, ctx.Driver.MemcpyD2H(buf, p))
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4 : i*4+4]))
	}
	return out
}

// uploadFloats allocates a device buffer holding vals.
func uploadFloats(t *testing.T, ctx core.GPUContext, vals []float32) backend.DevicePtr {
	t.Helper()
	p, err := ctx.AllocBuf(int64(len(vals)) * 4)
	require.NoError(t, err)
	require.NoError(t, ctx.Driver.SynchronizeDevice())
	require.NoError(t, ctx.Driver.MemcpyH2D(p, f32Bytes(vals)))
	t.Cleanup(func() { ctx.FreeBuf(p) })
	return p
}

func allFinite(v []float32) bool {
	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return false
		}
	}
	return true
}

// --- tiny tokenizer -----------------------------------------------------

// tinyPieces lists the vocabulary of the synthetic SentencePiece model:
// 0 unk, 1 bos, 2 eos, 3 the word-boundary marker, a-z, 0-9, punctuation,
// a handful of whole words, and the two UTF-8 bytes of an e-acute.
func tinyPieces() (pieces []string, scores []float32, types []int32) {
	add := func(p string, s float32, ty int32) {
		pieces = append(pieces, p)
		scores = append(scores, s)
		types = append(types, ty)
	}
	add("<unk>", 0, 2)
	add("<s>", 0, 3)
	add("</s>", 0, 3)
	add("▁", -2, 1)
	for c := 'a'; c <= 'z'; c++ {
		add(string(c), -3, 1)
	}
	for c := '0'; c <= '9'; c++ {
		add(string(c), -3, 1)
	}
	for _, c := range ".,!?;:" {
		add(string(c), -3, 1)
	}
	for c := 'A'; c <= 'Z'; c++ {
		add(string(c), -3, 1)
	}
	for _, w := range []string{"hello", "world", "this", "is", "a", "test", "Hello", "This", "Yes"} {
		add("▁"+w, -1, 1)
	}
	add("<0xC3>", 0, 6)
	add("<0xA9>", 0, 6)
	return
}

var tinyVocabSize = func() int { p, _, _ := tinyPieces(); return len(p) }()

// tinySPMBytes encodes tinyPieces as a SentencePiece unigram ModelProto.
func tinySPMBytes() []byte {
	pieces, scores, types := tinyPieces()
	var out []byte
	for i, p := range pieces {
		var pb []byte
		pb = protowire.AppendTag(pb, 1, protowire.BytesType)
		pb = protowire.AppendString(pb, p)
		pb = protowire.AppendTag(pb, 2, protowire.Fixed32Type)
		pb = protowire.AppendFixed32(pb, math.Float32bits(scores[i]))
		pb = protowire.AppendTag(pb, 3, protowire.VarintType)
		pb = protowire.AppendVarint(pb, uint64(types[i]))
		out = protowire.AppendTag(out, 1, protowire.BytesType)
		out = protowire.AppendBytes(out, pb)
	}
	var trainer []byte
	for _, kv := range [][2]uint64{{3, 1}, {35, 1}} {
		trainer = protowire.AppendTag(trainer, protowire.Number(kv[0]), protowire.VarintType)
		trainer = protowire.AppendVarint(trainer, kv[1])
	}
	out = protowire.AppendTag(out, 2, protowire.BytesType)
	out = protowire.AppendBytes(out, trainer)
	var norm []byte
	for _, kv := range [][2]uint64{{3, 1}, {4, 1}, {5, 1}} {
		norm = protowire.AppendTag(norm, protowire.Number(kv[0]), protowire.VarintType)
		norm = protowire.AppendVarint(norm, kv[1])
	}
	out = protowire.AppendTag(out, 3, protowire.BytesType)
	out = protowire.AppendBytes(out, norm)
	return out
}

func newTinyTokenizer(t *testing.T) *text.UnigramTokenizer {
	t.Helper()
	tok, err := text.LoadUnigramTokenizerFromSPM(tinySPMBytes())
	require.NoError(t, err)
	return tok
}

// --- tiny checkpoint ----------------------------------------------------

func addTransformerShapes(s map[string][]int64, prefix string, d, ff int, layerScale bool) {
	s[prefix+"norm1.weight"] = []int64{int64(d)}
	s[prefix+"norm1.bias"] = []int64{int64(d)}
	s[prefix+"norm2.weight"] = []int64{int64(d)}
	s[prefix+"norm2.bias"] = []int64{int64(d)}
	s[prefix+"self_attn.in_proj.weight"] = []int64{int64(3 * d), int64(d)}
	s[prefix+"self_attn.out_proj.weight"] = []int64{int64(d), int64(d)}
	s[prefix+"linear1.weight"] = []int64{int64(ff), int64(d)}
	s[prefix+"linear2.weight"] = []int64{int64(d), int64(ff)}
	if layerScale {
		s[prefix+"layer_scale_1.scale"] = []int64{int64(d)}
		s[prefix+"layer_scale_2.scale"] = []int64{int64(d)}
	}
}

// tinyShapes returns the name->shape table of a complete checkpoint for
// cfg, in the layout the loaders in this package expect.
func tinyShapes(cfg Config) map[string][]int64 {
	i64 := func(v ...int) []int64 {
		out := make([]int64, len(v))
		for i, x := range v {
			out[i] = int64(x)
		}
		return out
	}
	s := map[string][]int64{}
	D, L, F := cfg.DModel, cfg.LatentDim, cfg.FlowDim
	s["flow_lm.conditioner.embed.weight"] = i64(cfg.VocabSize+1, D)
	s["flow_lm.input_linear.weight"] = i64(D, L)
	s["flow_lm.out_norm.weight"] = i64(D)
	s["flow_lm.out_norm.bias"] = i64(D)
	s["flow_lm.out_eos.weight"] = i64(1, D)
	s["flow_lm.out_eos.bias"] = i64(1)
	s["flow_lm.bos_emb"] = i64(L)
	s["flow_lm.emb_mean"] = i64(L)
	s["flow_lm.emb_std"] = i64(L)
	s["flow_lm.flow_net.cond_embed.weight"] = i64(F, D)
	s["flow_lm.flow_net.cond_embed.bias"] = i64(F)
	s["flow_lm.flow_net.input_proj.weight"] = i64(F, L)
	s["flow_lm.flow_net.input_proj.bias"] = i64(F)
	s["flow_lm.flow_net.final_layer.linear.weight"] = i64(L, F)
	s["flow_lm.flow_net.final_layer.linear.bias"] = i64(L)
	s["flow_lm.flow_net.final_layer.adaLN_modulation.1.weight"] = i64(2*F, F)
	s["flow_lm.flow_net.final_layer.adaLN_modulation.1.bias"] = i64(2 * F)
	for i := 0; i < cfg.FlowDepth; i++ {
		p := fmt.Sprintf("flow_lm.flow_net.res_blocks.%d.", i)
		s[p+"adaLN_modulation.1.weight"] = i64(3*F, F)
		s[p+"adaLN_modulation.1.bias"] = i64(3 * F)
		s[p+"in_ln.weight"] = i64(F)
		s[p+"in_ln.bias"] = i64(F)
		s[p+"mlp.0.weight"] = i64(F, F)
		s[p+"mlp.0.bias"] = i64(F)
		s[p+"mlp.2.weight"] = i64(F, F)
		s[p+"mlp.2.bias"] = i64(F)
	}
	for c := 0; c < cfg.TimeConds; c++ {
		p := fmt.Sprintf("flow_lm.flow_net.time_embed.%d.", c)
		s[p+"freqs"] = i64(cfg.FreqEmbDim / 2)
		s[p+"mlp.0.weight"] = i64(F, cfg.FreqEmbDim)
		s[p+"mlp.0.bias"] = i64(F)
		s[p+"mlp.2.weight"] = i64(F, F)
		s[p+"mlp.2.bias"] = i64(F)
		s[p+"mlp.3.alpha"] = i64(F)
	}
	for l := 0; l < cfg.NumLayers; l++ {
		addTransformerShapes(s, fmt.Sprintf("flow_lm.transformer.layers.%d.", l), D, cfg.FFDim, false)
	}

	s["mimi.quantizer.output_proj.weight"] = i64(cfg.CodecDim, L, 1)
	s["mimi.upsample.convtr.convtr.weight"] = i64(cfg.CodecDim, 1, 2*cfg.UpsampleStride)
	for l := 0; l < cfg.MimiLayers; l++ {
		addTransformerShapes(s, fmt.Sprintf("mimi.decoder_transformer.transformer.layers.%d.", l), cfg.MimiDModel, cfg.MimiFF, true)
	}

	mult := 1
	for range cfg.CodecRatios {
		mult *= 2
	}
	ch := mult * cfg.CodecFilters
	s["mimi.decoder.model.0.conv.weight"] = i64(ch, cfg.CodecDim, cfg.CodecKernel)
	s["mimi.decoder.model.0.conv.bias"] = i64(ch)
	idx := 1
	for _, ratio := range cfg.CodecRatios {
		idx++
		p := fmt.Sprintf("mimi.decoder.model.%d.convtr.", idx)
		s[p+"weight"] = i64(ch, ch/2, 2*ratio)
		s[p+"bias"] = i64(ch / 2)
		ch /= 2
		idx++
		for j := 0; j < cfg.CodecResLayers; j++ {
			hidden := ch / cfg.CodecCompress
			p1 := fmt.Sprintf("mimi.decoder.model.%d.block.1.conv.", idx)
			p3 := fmt.Sprintf("mimi.decoder.model.%d.block.3.conv.", idx)
			s[p1+"weight"] = i64(hidden, ch, cfg.CodecResKernel)
			s[p1+"bias"] = i64(hidden)
			s[p3+"weight"] = i64(ch, hidden, 1)
			s[p3+"bias"] = i64(ch)
			idx++
		}
	}
	idx++
	p := fmt.Sprintf("mimi.decoder.model.%d.conv.", idx)
	s[p+"weight"] = i64(cfg.CodecChannels, ch, cfg.CodecLastKern)
	s[p+"bias"] = i64(cfg.CodecChannels)
	return s
}

// tinyValues fills one tensor with deterministic, well-conditioned
// values: norms near 1, frequencies positive, everything else small.
func tinyValues(name string, n int, rng *rand.Rand) []float32 {
	out := make([]float32, n)
	for i := range out {
		switch {
		case strings.HasSuffix(name, "norm.weight"), strings.HasSuffix(name, "norm1.weight"),
			strings.HasSuffix(name, "norm2.weight"), strings.HasSuffix(name, "in_ln.weight"),
			strings.HasSuffix(name, "alpha"), strings.HasSuffix(name, "emb_std"):
			out[i] = 1 + float32(rng.NormFloat64())*0.05
		case strings.HasSuffix(name, "freqs"):
			out[i] = 0.5 + float32(rng.Float64())
		case strings.HasSuffix(name, "scale"):
			out[i] = 0.1
		default:
			out[i] = float32(rng.NormFloat64()) * 0.3
		}
	}
	return out
}

func numel(shape []int64) int {
	n := 1
	for _, d := range shape {
		n *= int(d)
	}
	return n
}

// writeCheckpointFrom writes the shapes table as an fp32 safetensors file
// and returns its path.
func writeCheckpointFrom(t *testing.T, dir, file string, shapes map[string][]int64) string {
	t.Helper()
	rng := rand.New(rand.NewSource(1))
	names := make([]string, 0, len(shapes))
	for n := range shapes {
		names = append(names, n)
	}
	sortStrings(names)
	entries := make([]safetensors.Entry, 0, len(names))
	for _, n := range names {
		vals := tinyValues(n, numel(shapes[n]), rng)
		entries = append(entries, safetensors.Entry{Name: n, DType: "F32", Shape: shapes[n], Data: f32Bytes(vals)})
	}
	path := filepath.Join(dir, file)
	require.NoError(t, safetensors.WriteFile(path, entries))
	return path
}

func sortStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}

// writeTinyCheckpoint writes a complete tiny checkpoint.
func writeTinyCheckpoint(t *testing.T, dir string, cfg Config) string {
	t.Helper()
	return writeCheckpointFrom(t, dir, "model.safetensors", tinyShapes(cfg))
}

// loadTinyWeights loads a tiny checkpoint onto the CPU driver of ctx.
func loadTinyWeights(t *testing.T, ctx core.GPUContext, cfg Config) *Weights {
	t.Helper()
	path := writeTinyCheckpoint(t, t.TempDir(), cfg)
	w, err := LoadWeights(ctx.Driver, path, cfg)
	require.NoError(t, err)
	t.Cleanup(w.Close)
	return w
}

// --- tiny voice ---------------------------------------------------------

// voiceEntries builds the tensors of a voice file: per layer a
// [2,1,T,heads,headDim] cache and an int64 offset.
func voiceEntries(cfg Config, cacheLen int, offsetOf func(layer int) int64) []safetensors.Entry {
	rng := rand.New(rand.NewSource(7))
	var entries []safetensors.Entry
	for l := 0; l < cfg.NumLayers; l++ {
		shape := []int64{2, 1, int64(cacheLen), int64(cfg.NumHeads), int64(cfg.HeadDim())}
		vals := make([]float32, numel(shape))
		for i := range vals {
			vals[i] = float32(rng.NormFloat64()) * 0.3
		}
		entries = append(entries, safetensors.Entry{
			Name: fmt.Sprintf("transformer.layers.%d.self_attn/cache", l), DType: "F32", Shape: shape, Data: f32Bytes(vals),
		})
		off := make([]byte, 8)
		binary.LittleEndian.PutUint64(off, uint64(offsetOf(l)))
		entries = append(entries, safetensors.Entry{
			Name: fmt.Sprintf("transformer.layers.%d.self_attn/offset", l), DType: "I64", Shape: []int64{1}, Data: off,
		})
	}
	return entries
}

// writeTinyVoice writes a valid voice whose cache and offset are both
// prefix positions long.
func writeTinyVoice(t *testing.T, path string, cfg Config, prefix int) {
	t.Helper()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	require.NoError(t, safetensors.WriteFile(path, voiceEntries(cfg, prefix, func(int) int64 { return int64(prefix) })))
}

// newTinySynthesizer assembles a Synthesizer around the tiny checkpoint,
// the tiny tokenizer and a voices directory holding the default voice,
// without going through NewSynthesizer (which is hard-wired to the real
// English architecture).
func newTinySynthesizer(t *testing.T) *Synthesizer {
	t.Helper()
	cfg := tinyConfig()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	if err != nil {
		t.Skipf("skipping: no CPU platform (%v)", err)
	}
	stream, err := g.Driver.CreateStream()
	require.NoError(t, err)
	pool := gkvcache.NewBufferPool(g.Driver)

	dir := t.TempDir()
	writeTinyVoice(t, filepath.Join(dir, "voices", DEFAULT_VOICE+".safetensors"), cfg, 3)
	path := writeTinyCheckpoint(t, dir, cfg)
	w, err := LoadWeights(g.Driver, path, cfg)
	require.NoError(t, err)

	s := &Synthesizer{
		cfg: cfg, dir: dir, gp: g, pool: pool,
		ctx: core.GPUContext{
			Driver: g.Driver, Stream: stream, BufferPool: pool,
			Weights: &core.ModelLoader{Base: &core.BaseModelRunner{Gpuer: g}},
		},
		weights: w,
		tok:     newTinyTokenizer(t),
		voices:  map[string]*Voice{},
	}
	t.Cleanup(func() { _ = s.Close() })
	return s
}

// requireE2E skips real-checkpoint / real-hardware scenarios unless the
// caller opted in with CODER_E2E=1 (they load the 219 MB Pocket TTS
// checkpoint and run on PLATFORM_AUTO).
func requireE2E(t *testing.T) {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("skipping: real checkpoint/hardware scenario, set CODER_E2E=1")
	}
}
