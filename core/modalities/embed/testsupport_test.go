package embed

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/media/audio"
)

// Shared helpers of the embed package tests (helpers only, no Test funcs).
// They synthesize a tiny EmbeddingGemma 2 checkpoint on disk (config.json,
// model.safetensors, tokenizer.json) with deterministic pseudo-random weights
// so that the whole text/vision/audio pipeline runs on the CPU platform in
// milliseconds without any real model file.

// Dimensions of the synthetic checkpoint.
const (
	synthHidden   = 8  // text hidden size == vision/audio output width
	synthPLE      = 4  // hidden_size_per_layer_input
	synthInter    = 16 // text intermediate size
	synthLayers   = 2  // layer 0 sliding, layer 1 full attention
	synthHeads    = 2
	synthKVHeads  = 1
	synthHeadDim  = 4
	synthEmbDim   = 6
	synthVocab    = 24
	synthWindow   = 2
	synthAudioH   = 8
	synthAudioHD  = 4
	synthAudioOut = 4
	synthCh0      = 2
	synthCh1      = 2
	synthConvK    = 3
	synthVisH     = 8
	synthVisInter = 16
	synthVisHD    = 4
	synthPatch    = 2
	synthPoolK    = 2
	synthPosEmb   = 8
	synthMaxSoft  = 4
)

// Token ids of the synthetic tokenizer / config.
const (
	synthPadID   = 0
	synthEOSID   = 1
	synthBOSID   = 2
	synthImageID = 3
	synthAudioID = 4
	synthBOIID   = 5
	synthEOIID   = 6
	synthBOAID   = 7
	synthEOAID   = 8
)

// synthTensor is one float32 tensor to be written into a safetensors file.
type synthTensor struct {
	shape []uint64
	data  []float32
}

// synthOpts selects which parts of the synthetic checkpoint are generated.
type synthOpts struct {
	Vision  bool
	Audio   bool
	Clipped bool // audio use_clipped_linears with finite clip scalars
	// Drop removes the named tensors from model.safetensors.
	Drop []string
	// Config is applied to the config map before it is written.
	Config func(cfg map[string]any)
}

// writeSafetensors writes tensors (F32) to path in the safetensors format.
func writeSafetensors(t *testing.T, path string, tensors map[string]synthTensor) {
	t.Helper()
	meta := map[string]any{}
	var data []byte
	for name, tn := range tensors {
		start := uint64(len(data))
		for _, v := range tn.data {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			data = append(data, b[:]...)
		}
		meta[name] = map[string]any{
			"dtype":        "F32",
			"shape":        tn.shape,
			"data_offsets": []uint64{start, uint64(len(data))},
		}
	}
	header, err := json.Marshal(meta)
	require.NoError(t, err)
	buf := make([]byte, 8+len(header)+len(data))
	binary.LittleEndian.PutUint64(buf[0:8], uint64(len(header)))
	copy(buf[8:], header)
	copy(buf[8+len(header):], data)
	require.NoError(t, os.WriteFile(path, buf, 0o644))
}

// synthBuilder generates deterministic tensors.
type synthBuilder struct {
	rng     *rand.Rand
	tensors map[string]synthTensor
}

func newSynthBuilder() *synthBuilder {
	return &synthBuilder{rng: rand.New(rand.NewSource(7)), tensors: map[string]synthTensor{}}
}

// w adds a weight tensor with small random values.
func (b *synthBuilder) w(name string, shape ...uint64) {
	n := uint64(1)
	for _, s := range shape {
		n *= s
	}
	d := make([]float32, n)
	for i := range d {
		d[i] = float32(b.rng.NormFloat64() * 0.3)
	}
	b.tensors[name] = synthTensor{shape: shape, data: d}
}

// norm adds a norm-scale tensor around 1.
func (b *synthBuilder) norm(name string, n uint64) {
	d := make([]float32, n)
	for i := range d {
		d[i] = 1 + float32(b.rng.NormFloat64()*0.1)
	}
	b.tensors[name] = synthTensor{shape: []uint64{n}, data: d}
}

// scalar adds a one-element tensor.
func (b *synthBuilder) scalar(name string, v float32) {
	b.tensors[name] = synthTensor{shape: []uint64{1}, data: []float32{v}}
}

func (b *synthBuilder) text() {
	const H, P, I, L = synthHidden, synthPLE, synthInter, synthLayers
	b.w("language_model.embed_tokens.weight", synthVocab, H)
	b.w("language_model.ple.per_layer_model_projection.weight", L*P, H)
	b.norm("language_model.ple.per_layer_projection_norm.weight", P)
	b.norm("language_model.norm.weight", H)
	b.w("language_model.embedding_projection.weight", synthEmbDim, H)
	for i := 0; i < L; i++ {
		p := "language_model.layers." + string(rune('0'+i)) + "."
		b.norm(p+"input_layernorm.weight", H)
		b.norm(p+"post_attention_layernorm.weight", H)
		b.norm(p+"pre_feedforward_layernorm.weight", H)
		b.norm(p+"post_feedforward_layernorm.weight", H)
		b.w(p+"self_attn.q_proj.weight", synthHeads*synthHeadDim, H)
		b.w(p+"self_attn.k_proj.weight", synthKVHeads*synthHeadDim, H)
		b.w(p+"self_attn.v_proj.weight", synthKVHeads*synthHeadDim, H)
		b.w(p+"self_attn.o_proj.weight", H, synthHeads*synthHeadDim)
		b.norm(p+"self_attn.q_norm.weight", synthHeadDim)
		b.norm(p+"self_attn.k_norm.weight", synthHeadDim)
		b.w(p+"mlp.gate_proj.weight", I, H)
		b.w(p+"mlp.up_proj.weight", I, H)
		b.w(p+"mlp.down_proj.weight", H, I)
		b.w(p+"ple_block.per_layer_input_gate.weight", P, H)
		b.w(p+"ple_block.per_layer_projection.weight", H, P)
		b.norm(p+"ple_block.post_per_layer_input_norm.weight", H)
	}
	b.scalar("language_model.layers.1.layer_scalar", 0.5)
}

func (b *synthBuilder) vision() {
	const H, I = synthVisH, synthVisInter
	b.w("vision_tower.patch_embedder.input_proj.weight", H, 3*synthPatch*synthPatch)
	b.w("vision_tower.patch_embedder.position_embedding_table", 2, synthPosEmb, H)
	b.w("embed_vision.embedding_projection.weight", synthHidden, H)
	p := "vision_tower.encoder.layers.0."
	b.norm(p+"input_layernorm.weight", H)
	b.norm(p+"post_attention_layernorm.weight", H)
	b.norm(p+"pre_feedforward_layernorm.weight", H)
	b.norm(p+"post_feedforward_layernorm.weight", H)
	for _, n := range []string{"q_proj", "k_proj", "v_proj", "o_proj"} {
		b.w(p+"self_attn."+n+".linear.weight", H, H)
	}
	b.norm(p+"self_attn.q_norm.weight", synthVisHD)
	b.norm(p+"self_attn.k_norm.weight", synthVisHD)
	b.w(p+"mlp.gate_proj.linear.weight", I, H)
	b.w(p+"mlp.up_proj.linear.weight", I, H)
	b.w(p+"mlp.down_proj.linear.weight", H, I)
}

func (b *synthBuilder) audio(clipped bool) {
	const H, O = synthAudioH, synthAudioOut
	p := "audio_tower.subsample_conv_projection."
	b.w(p+"layer0.conv.weight", synthCh0, 1, 3, 3)
	b.norm(p+"layer0.norm.weight", synthCh0)
	b.w(p+"layer1.conv.weight", synthCh1, synthCh0, 3, 3)
	b.norm(p+"layer1.norm.weight", synthCh1)
	b.w(p+"input_proj_linear.weight", H, 32*synthCh1)
	lp := "audio_tower.layers.0."
	lin := func(prefix string, out, in uint64) {
		b.w(prefix+".linear.weight", out, in)
		if clipped {
			b.scalar(prefix+".input_min", -3)
			b.scalar(prefix+".input_max", 3)
			b.scalar(prefix+".output_min", -4)
			b.scalar(prefix+".output_max", 4)
		}
	}
	for _, f := range []string{"feed_forward1.", "feed_forward2."} {
		b.norm(lp+f+"pre_layer_norm.weight", H)
		b.norm(lp+f+"post_layer_norm.weight", H)
		lin(lp+f+"ffw_layer_1", 4*H, H)
		lin(lp+f+"ffw_layer_2", H, 4*H)
	}
	b.norm(lp+"norm_pre_attn.weight", H)
	b.norm(lp+"norm_post_attn.weight", H)
	b.norm(lp+"norm_out.weight", H)
	for _, n := range []string{"q_proj", "k_proj", "v_proj", "post"} {
		lin(lp+"self_attn."+n, H, H)
	}
	b.w(lp+"self_attn.relative_k_proj.weight", H, H)
	b.w(lp+"self_attn.per_dim_scale", synthAudioHD)
	b.norm(lp+"lconv1d.pre_layer_norm.weight", H)
	b.norm(lp+"lconv1d.conv_norm.weight", H)
	lin(lp+"lconv1d.linear_start", 2*H, H)
	lin(lp+"lconv1d.linear_end", H, H)
	b.w(lp+"lconv1d.depthwise_conv1d.weight", H, 1, synthConvK)
	b.w("audio_tower.output_proj.weight", O, H)
	b.w("audio_tower.output_proj.bias", O)
	b.w("embed_audio.embedding_projection.weight", synthHidden, O)
}

// synthGemma2Config returns the config.json map for the synthetic checkpoint.
func synthGemma2Config(o synthOpts) map[string]any {
	cfg := map[string]any{
		"model_type":      "embedding_gemma2",
		"image_token_id":  synthImageID,
		"audio_token_id":  synthAudioID,
		"boi_token_id":    synthBOIID,
		"eoi_token_id":    synthEOIID,
		"boa_token_id":    synthBOAID,
		"eoa_token_index": synthEOAID,
		"text_config": map[string]any{
			"hidden_size":                 synthHidden,
			"hidden_size_per_layer_input": synthPLE,
			"intermediate_size":           synthInter,
			"num_hidden_layers":           synthLayers,
			"num_attention_heads":         synthHeads,
			"num_key_value_heads":         synthKVHeads,
			"head_dim":                    synthHeadDim,
			"embedding_dim":               synthEmbDim,
			"vocab_size":                  synthVocab,
			"sliding_window":              synthWindow,
			"rms_norm_eps":                1e-6,
			"layer_types":                 []string{"sliding_attention", "full_attention"},
			"pad_token_id":                synthPadID,
			"bos_token_id":                synthBOSID,
			"eos_token_id":                synthEOSID,
			"rope_parameters": map[string]any{
				"full_attention":    map[string]any{"rope_theta": 1000000.0},
				"sliding_attention": map[string]any{"rope_theta": 10000.0},
			},
		},
	}
	if o.Vision {
		cfg["vision_config"] = map[string]any{
			"hidden_size":             synthVisH,
			"intermediate_size":       synthVisInter,
			"num_hidden_layers":       1,
			"num_attention_heads":     synthHeads,
			"head_dim":                synthVisHD,
			"patch_size":              synthPatch,
			"pooling_kernel_size":     synthPoolK,
			"position_embedding_size": synthPosEmb,
			"default_output_length":   synthMaxSoft,
			"rms_norm_eps":            1e-6,
			"rope_parameters":         map[string]any{"rope_theta": 100.0},
		}
	}
	if o.Audio {
		cfg["audio_config"] = map[string]any{
			"hidden_size":               synthAudioH,
			"num_hidden_layers":         1,
			"num_attention_heads":       synthHeads,
			"output_proj_dims":          synthAudioOut,
			"attention_chunk_size":      12,
			"attention_context_left":    13,
			"attention_context_right":   0,
			"attention_logit_cap":       50.0,
			"conv_kernel_size":          synthConvK,
			"residual_weight":           0.5,
			"gradient_clipping":         1e10,
			"rms_norm_eps":              1e-6,
			"subsampling_conv_channels": []int{synthCh0, synthCh1},
			"use_clipped_linears":       o.Clipped,
		}
	}
	return cfg
}

// synthTokenizerJSON is a tiny vocab-only tokenizer.json.
func synthTokenizerJSON() map[string]any {
	vocab := map[string]int{
		"<pad>": synthPadID, "<eos>": synthEOSID, "<bos>": synthBOSID,
		"<|image|>": synthImageID, "<|audio|>": synthAudioID,
		"<boi>": synthBOIID, "<eoi>": synthEOIID, "<boa>": synthBOAID, "<eoa>": synthEOAID,
		"a": 9, "b": 10, "c": 11, "d": 12, "e": 13, "h": 14, "l": 15, "o": 16,
		"w": 17, "r": 18, "t": 19, "x": 20, " ": 21, "▁": 22, "y": 23,
	}
	return map[string]any{"model": map[string]any{"vocab": vocab}}
}

// writeSynthGemma2Dir writes the synthetic checkpoint into dir.
func writeSynthGemma2Dir(t *testing.T, dir string, o synthOpts) {
	t.Helper()
	cfg := synthGemma2Config(o)
	if o.Config != nil {
		o.Config(cfg)
	}
	raw, err := json.Marshal(cfg)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644))

	b := newSynthBuilder()
	b.text()
	if o.Vision {
		b.vision()
	}
	if o.Audio {
		b.audio(o.Clipped)
	}
	for _, name := range o.Drop {
		delete(b.tensors, name)
	}
	writeSafetensors(t, filepath.Join(dir, "model.safetensors"), b.tensors)

	tok, err := json.Marshal(synthTokenizerJSON())
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer.json"), tok, 0o644))
}

// synthGemma2Dir creates a fresh temp directory holding a synthetic checkpoint.
func synthGemma2Dir(t *testing.T, o synthOpts) string {
	t.Helper()
	dir := t.TempDir()
	writeSynthGemma2Dir(t, dir, o)
	return dir
}

// newCPUGpuer returns a CPU-platform Gpuer closed at test end.
func newCPUGpuer(t *testing.T) *gpuer.Gpuer {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	require.NotNil(t, g)
	require.NotNil(t, g.Driver)
	t.Cleanup(func() { _ = g.Close() })
	return g
}

// synthPCM returns n samples of a deterministic 440 Hz-ish tone at 16 kHz.
func synthPCM(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(0.5 * math.Sin(2*math.Pi*440*float64(i)/16000))
	}
	return out
}

// ---- real-checkpoint fixtures (only used by guarded reference subtests)

const (
	gemma2CkptDir       = "../../../.cache/embeddinggemma-2"
	gemma2AudioTestCkpt = gemma2CkptDir
	gemma2AudioTestWav  = "../../../.cache/speech.wav"
	gemma2TestImage     = "../../../.cache/test_mountain.jpg"
	// PNG of the exact pixels PIL (libjpeg) decodes from test_mountain.jpg. Go
	// image/jpeg differs from libjpeg by up to +-4 LSB per channel, which the
	// 16-layer tower amplifies, so tight parity is asserted on the lossless copy.
	gemma2TestImagePNG = "testdata/test_mountain_pildecoded.png"
)

// requireRealGemma2 skips unless the slow real-checkpoint reference checks are
// enabled (CODER_E2E=1) and the EmbeddingGemma 2 checkpoint exists.
func requireRealGemma2(t *testing.T) {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real-checkpoint reference check: set CODER_E2E=1 to run")
	}
	if _, err := os.Stat(gemma2CkptDir + "/model.safetensors"); err != nil {
		t.Skipf("no EmbeddingGemma 2 checkpoint: %v", err)
	}
}

type gemma2AudioRef struct {
	Name        string      `json:"name"`
	NumSamples  int         `json:"num_samples"`
	MelFrames   int         `json:"mel_frames"`
	FeatureHead [][]float64 `json:"feature_head_rows"`
	SoftTokens  int         `json:"audio_soft_tokens"`
	SoftHead    [][]float64 `json:"audio_soft_head"`
	SoftSum     float64     `json:"audio_soft_sum"`
	InputIDs    []int       `json:"input_ids"`
}

type gemma2ImageRef struct {
	Name          string      `json:"name"`
	ImageSize     []int       `json:"image_size"`
	NumValid      int         `json:"num_valid_patches"`
	PixelHeadRows [][]float64 `json:"pixel_head_rows"`
	PositionRows  [][]int     `json:"position_rows"`
	SoftTokens    int         `json:"image_soft_tokens"`
	SoftHead      [][]float64 `json:"image_soft_head"`
	SoftSum       float64     `json:"image_soft_sum"`
}

type gemma2E2ERef struct {
	Name      string    `json:"name"`
	InputIDs  []int     `json:"input_ids"`
	Embedding []float64 `json:"embedding"`
}

// loadGemma2Cases decodes the "cases" array of the PyTorch reference file into
// out (a pointer to a slice); skips when the reference file is absent.
func loadGemma2Cases(t *testing.T, out any) {
	t.Helper()
	raw, err := os.ReadFile("testdata/embeddinggemma2_reference.json")
	if err != nil {
		t.Skipf("no reference: %v", err)
	}
	wrapper := struct {
		Cases json.RawMessage `json:"cases"`
	}{}
	require.NoError(t, json.Unmarshal(raw, &wrapper))
	require.NoError(t, json.Unmarshal(wrapper.Cases, out))
}

func loadGemma2AudioFixture(t *testing.T) (gemma2AudioRef, []float32) {
	t.Helper()
	var cases []gemma2AudioRef
	loadGemma2Cases(t, &cases)
	var ref gemma2AudioRef
	for _, c := range cases {
		if c.Name == "audio" {
			ref = c
		}
	}
	require.NotEmpty(t, ref.Name, "no audio case in reference")
	pcm, sr, err := audio.ReadWAVFile(gemma2AudioTestWav)
	if err != nil {
		t.Skipf("no speech.wav: %v", err)
	}
	require.Equal(t, 16000, sr, "speech.wav sample rate")
	if len(pcm) > ref.NumSamples {
		pcm = pcm[:ref.NumSamples]
	}
	return ref, pcm
}

func loadGemma2ImageRef(t *testing.T) gemma2ImageRef {
	t.Helper()
	var cases []gemma2ImageRef
	loadGemma2Cases(t, &cases)
	for _, c := range cases {
		if c.Name == "image" {
			return c
		}
	}
	require.FailNow(t, "no image case in reference")
	return gemma2ImageRef{}
}

func loadGemma2E2ERefs(t *testing.T) map[string]gemma2E2ERef {
	t.Helper()
	var cases []gemma2E2ERef
	loadGemma2Cases(t, &cases)
	m := map[string]gemma2E2ERef{}
	for _, c := range cases {
		m[c.Name] = c
	}
	return m
}

// gemma2Compare asserts cosine similarity and max abs difference of got vs want.
func gemma2Compare(t *testing.T, name string, got []float32, want []float64, minCos, maxAbs float64) {
	t.Helper()
	require.Equal(t, len(want), len(got), name)
	var dot, na, nb, md float64
	for i := range got {
		g, w := float64(got[i]), want[i]
		dot += g * w
		na += g * g
		nb += w * w
		md = math.Max(md, math.Abs(g-w))
	}
	cos := dot / math.Sqrt(na*nb)
	t.Logf("%s: cosine=%.7f max|diff|=%.3g norm=%.5f", name, cos, md, math.Sqrt(na))
	require.GreaterOrEqual(t, cos, minCos, name+" cosine")
	require.LessOrEqual(t, md, maxAbs, name+" max abs diff")
}

// downloadDevice copies n float32 values from a device buffer to the host.
func downloadDevice(t *testing.T, g *gpuer.Gpuer, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	out := make([]float32, n)
	require.NoError(t, backend.ReadSlice(g.Driver, p, out))
	return out
}

// uploadDevice copies data to a new device buffer freed at test end.
func uploadDevice[T any](t *testing.T, g *gpuer.Gpuer, data []T) backend.DevicePtr {
	t.Helper()
	p, err := backend.AllocSlice(g.Driver, data)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Driver.Free(p) })
	return p
}

// allFinite reports whether every value is finite.
func allFinite(v []float32) bool {
	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return false
		}
	}
	return true
}
