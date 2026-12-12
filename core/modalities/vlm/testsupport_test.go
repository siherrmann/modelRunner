package vlm

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	goimage "image"
	"image/color"
	"image/png"
	"math"
	"math/cmplx"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/require"
)

// requireE2E skips heavyweight scenarios (real model files, big GPU work)
// unless CODER_E2E=1 is set. Unit runs stay fast and hermetic.
func requireE2E(t *testing.T) {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("heavy real-model scenario: set CODER_E2E=1 to run")
	}
}

// skipIfNoCompiledPath skips when the backend has no compiled-replay primitive.
func skipIfNoCompiledPath(t *testing.T, err error) {
	t.Helper()
	if errors.Is(err, backend.ErrBatchUnsupported) {
		t.Skipf("backend has no compiled-replay primitive, so generation cannot execute: %v", err)
	}
}

// cpuEnv bundles a CPU gpuer, a stream, a buffer pool and a GPUContext.
type cpuEnv struct {
	G      *gpuer.Gpuer
	Stream backend.Stream
	Pool   *gkvcache.BufferPool
	Ctx    core.GPUContext
}

// newCPUEnv builds a CPU backed environment and registers cleanup.
func newCPUEnv(t *testing.T) *cpuEnv {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err)
	t.Cleanup(func() { g.Close() })

	stream, err := g.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Driver.DestroyStream(stream) })

	pool := gkvcache.NewBufferPool(g.Driver)
	t.Cleanup(func() { pool.Clear() })

	loader := &core.ModelLoader{Base: &core.BaseModelRunner{Gpuer: g}}
	return &cpuEnv{
		G: g, Stream: stream, Pool: pool,
		Ctx: core.GPUContext{Driver: g.Driver, Stream: stream, BufferPool: pool, Weights: loader},
	}
}

// uploadF32 allocates a device buffer holding vals.
func uploadF32(t *testing.T, d backend.GPUDriver, vals []float32) backend.DevicePtr {
	t.Helper()
	p, err := d.Alloc(int64(len(vals) * 4))
	require.NoError(t, err)
	buf := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	require.NoError(t, d.MemcpyH2D(p, buf))
	t.Cleanup(func() { _ = d.Free(p) })
	return p
}

// downloadF32 reads n float32 values back from a device buffer.
func downloadF32(t *testing.T, d backend.GPUDriver, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	buf := make([]byte, n*4)
	require.NoError(t, d.MemcpyD2H(buf, p))
	out := make([]float32, n)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
	}
	return out
}

// mockTensorProvider is a tiny in-memory core.TensorFloat32Provider.
type mockTensorProvider struct {
	tensors map[string][]float32
}

func (m *mockTensorProvider) GetTensorFloat32(name string) ([]float32, error) {
	if data, ok := m.tensors[name]; ok {
		return data, nil
	}
	return nil, fmt.Errorf("tensor %q not found", name)
}

func (m *mockTensorProvider) HasTensor(name string) bool {
	_, ok := m.tensors[name]
	return ok
}

func (m *mockTensorProvider) TensorNames() []string {
	names := make([]string, 0, len(m.tensors))
	for k := range m.tensors {
		names = append(names, k)
	}
	return names
}

// detVals returns n deterministic small pseudo-random values.
func detVals(n, seed int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(math.Sin(float64(i+1)*0.37+float64(seed))) * 0.3
	}
	return out
}

// tinyGemma4Spec is a miniature Gemma4 vision spec that runs in milliseconds on CPU.
func tinyGemma4Spec() *VisionEncoderSpec {
	return &VisionEncoderSpec{
		HiddenDim: 8, NumLayers: 1, NumHeads: 2, HeadDim: 4, IntermediateSize: 16,
		PatchSize: 2, PoolingKernelSize: 2, RMSNormEps: 1e-6, RopeTheta: 100,
		LLMHiddenDim: 6, PositionEmbeddingSize: 8, MaxSoftTokens: 4,
	}
}

// tinyGemma4Provider builds a complete synthetic vision checkpoint for tinyGemma4Spec.
func tinyGemma4Provider() *mockTensorProvider {
	s := tinyGemma4Spec()
	h, in := s.HiddenDim, s.IntermediateSize
	patchDim := 3 * s.PatchSize * s.PatchSize
	ones := func(n int) []float32 {
		o := make([]float32, n)
		for i := range o {
			o[i] = 1
		}
		return o
	}
	t := map[string][]float32{
		"model.vision_tower.patch_embedder.input_proj.weight":        detVals(h*patchDim, 1),
		"model.vision_tower.patch_embedder.position_embedding_table": detVals(2*s.PositionEmbeddingSize*h, 2),
		"model.embed_vision.embedding_projection.weight":             detVals(s.LLMHiddenDim*h, 3),
	}
	for i := 0; i < s.NumLayers; i++ {
		p := fmt.Sprintf("model.vision_tower.encoder.layers.%d", i)
		t[p+".input_layernorm.weight"] = ones(h)
		t[p+".post_attention_layernorm.weight"] = ones(h)
		t[p+".pre_feedforward_layernorm.weight"] = ones(h)
		t[p+".post_feedforward_layernorm.weight"] = ones(h)
		t[p+".self_attn.q_proj.linear.weight"] = detVals(h*h, 4)
		t[p+".self_attn.k_proj.linear.weight"] = detVals(h*h, 5)
		t[p+".self_attn.v_proj.linear.weight"] = detVals(h*h, 6)
		t[p+".self_attn.o_proj.linear.weight"] = detVals(h*h, 7)
		t[p+".self_attn.q_norm.weight"] = ones(s.HeadDim)
		t[p+".self_attn.k_norm.weight"] = ones(s.HeadDim)
		t[p+".self_attn.q_proj.input_min"] = []float32{-5}
		t[p+".self_attn.q_proj.input_max"] = []float32{5}
		t[p+".mlp.gate_proj.linear.weight"] = detVals(in*h, 8)
		t[p+".mlp.up_proj.linear.weight"] = detVals(in*h, 9)
		t[p+".mlp.down_proj.linear.weight"] = detVals(h*in, 10)
	}
	return &mockTensorProvider{tensors: t}
}

// tinyGemma4Patches returns a 4x4 patch grid (16 patches) of valid inputs.
func tinyGemma4Patches() (patches []float32, xPos, yPos []int32, gridH, gridW int) {
	gridH, gridW = 4, 4
	patches = detVals(gridH*gridW*12, 11)
	for i := range patches {
		patches[i] = patches[i] + 0.5
	}
	for y := 0; y < gridH; y++ {
		for x := 0; x < gridW; x++ {
			xPos = append(xPos, int32(x))
			yPos = append(yPos, int32(y))
		}
	}
	return
}

// requireFinite fails when any value is NaN or Inf.
func requireFinite(t *testing.T, vals []float32) {
	t.Helper()
	for i, v := range vals {
		require.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0), "non-finite value at index %d", i)
	}
}

// newTinyGemma4Encoder builds a synthetic CPU encoder; the caller owns Close.
func newTinyGemma4Encoder(t *testing.T, env *cpuEnv) *Gemma4VisionEncoder {
	t.Helper()
	enc, err := NewGemma4VisionEncoder(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4Provider(), tinyGemma4Spec())
	require.NoError(t, err)
	return enc
}

// uploadF32Int allocates a device buffer holding int32 values.
func uploadF32Int(t *testing.T, d backend.GPUDriver, vals []int32) backend.DevicePtr {
	t.Helper()
	p, err := d.Alloc(int64(len(vals) * 4))
	require.NoError(t, err)
	buf := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], uint32(v))
	}
	require.NoError(t, d.MemcpyH2D(p, buf))
	t.Cleanup(func() { _ = d.Free(p) })
	return p
}

// GEMMA_4_VISION_CHECKPOINT_PATH is the real google/gemma-4-E4B-it safetensors
// checkpoint (language, vision and audio towers in one file). It is not
// committed; tests that use it skip cleanly when it is absent.
const GEMMA_4_VISION_CHECKPOINT_PATH = "../../../.cache/gemma-4-E4B-it/model.safetensors"

// requireGemma4VisionCheckpoint opens the real checkpoint or skips.
func requireGemma4VisionCheckpoint(t *testing.T) *safetensors.Reader {
	t.Helper()
	if _, err := os.Stat(GEMMA_4_VISION_CHECKPOINT_PATH); err != nil {
		t.Skipf("real Gemma 4 vision checkpoint not present at %s: %v", GEMMA_4_VISION_CHECKPOINT_PATH, err)
	}
	r, err := safetensors.ParseFileWithDirectDisk(GEMMA_4_VISION_CHECKPOINT_PATH, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// gemma4TestSpec is the E4B preset with a small soft-token budget.
func gemma4TestSpec() *model.ModelSpec {
	spec := model.PresetGemma4E4B()
	spec.Vision.MaxSoftTokens = 70
	return spec
}

// ---- synthetic GGUF builders ----

func writeGGUFStr(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

type testTensorInfo struct {
	Name string
	Dims []uint64
	Type uint32
	Data []byte
}

// createTestGGUF assembles a tiny valid GGUF v3 file from metadata and tensors.
func createTestGGUF(t *testing.T, meta map[string]any, tensors []testTensorInfo) []byte {
	t.Helper()
	headerBuf := new(bytes.Buffer)
	headerBuf.WriteString("GGUF")
	_ = binary.Write(headerBuf, binary.LittleEndian, uint32(3))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(meta)))

	for k, v := range meta {
		writeGGUFStr(headerBuf, k)
		switch val := v.(type) {
		case uint32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(4))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case bool:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(7))
			if val {
				headerBuf.WriteByte(1)
			} else {
				headerBuf.WriteByte(0)
			}
		case float32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(6))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case string:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(8))
			writeGGUFStr(headerBuf, val)
		case []string:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(8))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, s := range val {
				writeGGUFStr(headerBuf, s)
			}
		case []float32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(6))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, f := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, f)
			}
		case uint64:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(10))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		default:
			require.FailNowf(t, "unsupported meta type", "%T", v)
		}
	}

	var tensorOffset uint64
	var tensorDataBuf bytes.Buffer
	for _, tInfo := range tensors {
		writeGGUFStr(headerBuf, tInfo.Name)
		_ = binary.Write(headerBuf, binary.LittleEndian, uint32(len(tInfo.Dims)))
		for _, d := range tInfo.Dims {
			_ = binary.Write(headerBuf, binary.LittleEndian, d)
		}
		_ = binary.Write(headerBuf, binary.LittleEndian, tInfo.Type)
		_ = binary.Write(headerBuf, binary.LittleEndian, tensorOffset)

		tensorDataBuf.Write(tInfo.Data)
		tensorOffset += uint64(len(tInfo.Data))
	}

	headerBytes := headerBuf.Bytes()
	alignment := 32
	padding := (alignment - (len(headerBytes) % alignment)) % alignment
	headerBytes = append(headerBytes, make([]byte, padding)...)

	return append(headerBytes, tensorDataBuf.Bytes()...)
}

// writeSyntheticMMProj writes a synthetic mmproj GGUF and opens it.
func writeSyntheticMMProj(t *testing.T, meta map[string]any, tensors []testTensorInfo) *mmproj.File {
	t.Helper()
	path := filepath.Join(t.TempDir(), "mmproj.gguf")
	require.NoError(t, os.WriteFile(path, createTestGGUF(t, meta, tensors), 0o644))
	f, err := mmproj.Open(path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	return f
}

// f32TensorInfo builds a testTensorInfo for an F32 tensor of zeros.
func f32TensorInfo(name string, dims ...uint64) testTensorInfo {
	n := uint64(1)
	for _, d := range dims {
		n *= d
	}
	return testTensorInfo{Name: name, Dims: dims, Type: 0, Data: make([]byte, n*4)}
}

// createSyntheticVLMLLM writes a one-layer llama GGUF with a 5-token vocab.
func createSyntheticVLMLLM(t *testing.T) string {
	t.Helper()
	return createSyntheticVLMLLMIn(t, t.TempDir())
}

// createSyntheticVLMLLMIn is createSyntheticVLMLLM writing into dir.
func createSyntheticVLMLLMIn(t *testing.T, dir string) string {
	t.Helper()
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

	tokenEmbdData := make([]byte, 64*5*4)
	for tk := 0; tk < 5; tk++ {
		for i := 0; i < 64; i++ {
			binary.LittleEndian.PutUint32(tokenEmbdData[(tk*64+i)*4:], math.Float32bits(1.0))
		}
	}
	normData := make([]byte, 64*4)
	for i := 0; i < 64; i++ {
		binary.LittleEndian.PutUint32(normData[i*4:], math.Float32bits(1.0))
	}
	outputWeightData := make([]byte, 64*5*4)
	for i := 0; i < 64; i++ {
		binary.LittleEndian.PutUint32(outputWeightData[(3*64+i)*4:], math.Float32bits(2.0))
	}

	tensors := []testTensorInfo{
		{"token_embd.weight", []uint64{64, 5}, 0, tokenEmbdData},
		{"output_norm.weight", []uint64{64}, 0, normData},
		{"output.weight", []uint64{64, 5}, 0, outputWeightData},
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

	filePath := filepath.Join(dir, "vlm_llm.gguf")
	require.NoError(t, os.WriteFile(filePath, createTestGGUF(t, meta, tensors), 0o644))
	return filePath
}

// writeSolidPNG writes a solid-colour PNG and returns its path.
func writeSolidPNG(t *testing.T, w, h int) string {
	t.Helper()
	img := goimage.NewRGBA(goimage.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{R: 200, G: 100, B: 50, A: 255})
		}
	}
	path := filepath.Join(t.TempDir(), "test.png")
	f, err := os.Create(path)
	require.NoError(t, err)
	require.NoError(t, png.Encode(f, img))
	require.NoError(t, f.Close())
	return path
}

// syntheticSigLIPProvider supplies zero SigLIP/Idefics3 tensors for a 1-layer tower.
func syntheticSigLIPProvider() *mockTensorProvider {
	return &mockTensorProvider{tensors: map[string][]float32{
		"v.patch_embd.weight":     make([]float32, 768*3*16*16),
		"v.patch_embd.bias":       make([]float32, 768),
		"v.position_embd.weight":  make([]float32, 1024*768),
		"v.post_ln.weight":        make([]float32, 768),
		"v.post_ln.bias":          make([]float32, 768),
		"v.blk.0.ln1.weight":      make([]float32, 768),
		"v.blk.0.ln1.bias":        make([]float32, 768),
		"v.blk.0.attn_q.weight":   make([]float32, 768*768),
		"v.blk.0.attn_q.bias":     make([]float32, 768),
		"v.blk.0.attn_k.weight":   make([]float32, 768*768),
		"v.blk.0.attn_k.bias":     make([]float32, 768),
		"v.blk.0.attn_v.weight":   make([]float32, 768*768),
		"v.blk.0.attn_v.bias":     make([]float32, 768),
		"v.blk.0.attn_out.weight": make([]float32, 768*768),
		"v.blk.0.attn_out.bias":   make([]float32, 768),
		"v.blk.0.ln2.weight":      make([]float32, 768),
		"v.blk.0.ln2.bias":        make([]float32, 768),
		"v.blk.0.ffn_down.weight": make([]float32, 3072*768),
		"v.blk.0.ffn_down.bias":   make([]float32, 3072),
		"v.blk.0.ffn_up.weight":   make([]float32, 768*3072),
		"v.blk.0.ffn_up.bias":     make([]float32, 768),
		"mm.core.fc.weight":       make([]float32, 12288*576),
		"mm.core.fc.bias":         make([]float32, 576),
	}}
}

// newSyntheticVLMRunner builds a fully wired CPU VisionLanguageRunner around a
// synthetic LLM and zero-weight vision tower. It returns the runner and a PNG path.
func newSyntheticVLMRunner(t *testing.T) (*VisionLanguageRunner, string) {
	t.Helper()
	// the temp dir is created first so it is removed last: the runner holds the GGUF open
	llmPath := createSyntheticVLMLLM(t)
	r, err := newVisionLanguageRunner(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })

	mr, err := llm.NewModelRunner(llmPath, llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
	require.NoError(t, err)
	r.LLMRunner = mr

	pool := gkvcache.NewBufferPool(r.Driver)
	t.Cleanup(func() { pool.Clear() })
	r.BufferPool = pool

	stream, err := r.Driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Driver.DestroyStream(stream) })
	r.Stream = stream

	provider := syntheticSigLIPProvider()
	enc, err := NewSigLIPVisionEncoderWithProvider(r.Driver, r.Engine, stream, pool, provider)
	require.NoError(t, err)
	enc.Engine = r.Engine
	enc.NumLayers = 1
	r.VisionEncoder = enc

	proj, err := NewIdefics3ProjectorWithProvider(r.Driver, r.Engine, stream, pool, provider)
	require.NoError(t, err)
	proj.Engine = r.Engine
	r.Projector = proj

	r.UniVocab = &text.UnifiedVocabulary{
		TokenToID: map[string]int{
			"<image>":                   49190,
			"<fake_token_around_image>": 49189,
			"<global-img>":              49152,
			"<end_of_utterance>":        49279,
		},
		IDToToken: []string{"<unk>", "<s>", "</s>", "hello", "world"},
	}
	return r, writeSolidPNG(t, 32, 32)
}

// ---- synthetic mmproj fixtures ----

// mappingTensors emits one tiny F32 tensor for every non-optional rule of the
// mapping (block rules for blocks 0..blocks-1), named by the stored name.
func mappingTensors(m mmproj.Mapping, blocks int) []testTensorInfo {
	var out []testTensorInfo
	for _, r := range m.Global {
		if r.Optional {
			continue
		}
		out = append(out, f32TensorInfo(r.Stored[0], 2))
	}
	for b := 0; b < blocks; b++ {
		for _, r := range m.Block {
			if r.Optional {
				continue
			}
			out = append(out, f32TensorInfo(fmt.Sprintf(r.Stored[0], b), 2))
		}
	}
	return out
}

// syntheticGemma4MMProj writes a miniature Gemma 4 mmproj with a vision tower
// (1 block) and optionally an audio tower (1 block) that projects into llmDim.
func syntheticGemma4MMProj(t *testing.T, llmDim uint32, withAudio bool, mutate func(map[string]any)) (string, *mmproj.File) {
	t.Helper()
	meta := map[string]any{
		"general.architecture":                     "clip",
		"general.alignment":                        uint64(32),
		"clip.has_vision_encoder":                  true,
		"clip.vision.projector_type":               "gemma4v",
		"clip.vision.embedding_length":             uint32(8),
		"clip.vision.block_count":                  uint32(1),
		"clip.vision.attention.head_count":         uint32(2),
		"clip.vision.feed_forward_length":          uint32(16),
		"clip.vision.patch_size":                   uint32(2),
		"clip.vision.projection_dim":               llmDim,
		"clip.vision.attention.layer_norm_epsilon": float32(1e-6),
	}
	tensors := mappingTensors(Gemma4VisionMMProjMapping, 1)
	// position table dims are [hidden, positions, 2]: the loader reads dims[1]
	for i := range tensors {
		if tensors[i].Name == "v.position_embd.weight" {
			tensors[i] = f32TensorInfo("v.position_embd.weight", 8, 16, 2)
		}
	}
	if withAudio {
		meta["clip.has_audio_encoder"] = true
		meta["clip.audio.projector_type"] = "gemma4a"
		meta["clip.audio.embedding_length"] = uint32(8)
		meta["clip.audio.block_count"] = uint32(1)
		meta["clip.audio.attention.head_count"] = uint32(2)
		meta["clip.audio.feed_forward_length"] = uint32(16)
		meta["clip.audio.projection_dim"] = llmDim
		meta["clip.audio.num_mel_bins"] = uint32(16)
		meta["clip.audio.attention.layer_norm_epsilon"] = float32(1e-6)
		for _, ti := range mappingTensors(Gemma4AudioMMProjMapping, 1) {
			switch ti.Name {
			case "a.blk.0.conv_dw.weight":
				ti = f32TensorInfo(ti.Name, 5, 8)
			case "a.pre_encode.out.bias":
				ti = f32TensorInfo(ti.Name, 12)
			}
			tensors = append(tensors, ti)
		}
	}
	if mutate != nil {
		mutate(meta)
	}
	path := filepath.Join(t.TempDir(), "mmproj-gemma4.gguf")
	require.NoError(t, os.WriteFile(path, createTestGGUF(t, meta, tensors), 0o644))
	f, err := mmproj.Open(path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	return path, f
}

// ---- synthetic Qwen2.5-VL mmproj fixture ----

// tinyQwenCfg is the miniature Qwen2.5-VL vision config the synthetic mmproj encodes.
func tinyQwenCfg() *Qwen25VLVisionConfig {
	return &Qwen25VLVisionConfig{
		EmbeddingDim: 16, Depth: 2, NumHeads: 2, InterDim: 12, PatchSize: 2,
		OutHiddenDim: 64, NormEps: 1e-6, WAPattern: 2, WindowSize: 8,
	}
}

// tinyQwenRaw returns the stored (GGUF-side) tensors of the miniature tower.
func tinyQwenRaw(temporal int) map[string][]float32 {
	c := tinyQwenCfg()
	e, in, out := c.EmbeddingDim, c.InterDim, c.OutHiddenDim
	mergedIn := 4 * e
	seed := 0
	next := func(n int) []float32 {
		seed++
		return detVals(n, seed)
	}
	raw := map[string][]float32{
		"v.patch_embd.weight": next(e * 3 * c.PatchSize * c.PatchSize),
		"v.post_ln.weight":    next(e),
		"mm.0.weight":         next(mergedIn * mergedIn),
		"mm.0.bias":           next(mergedIn),
		"mm.2.weight":         next(mergedIn * out),
		"mm.2.bias":           next(out),
	}
	if temporal == 2 {
		raw["v.patch_embd.weight.1"] = next(e * 3 * c.PatchSize * c.PatchSize)
	}
	for l := 0; l < c.Depth; l++ {
		p := fmt.Sprintf("v.blk.%d.", l)
		raw[p+"ln1.weight"] = next(e)
		raw[p+"ln2.weight"] = next(e)
		for _, n := range []string{"attn_q", "attn_k", "attn_v", "attn_out"} {
			raw[p+n+".weight"] = next(e * e)
			raw[p+n+".bias"] = next(e)
		}
		raw[p+"ffn_gate.weight"] = next(in * e)
		raw[p+"ffn_gate.bias"] = next(in)
		raw[p+"ffn_up.weight"] = next(in * e)
		raw[p+"ffn_up.bias"] = next(in)
		raw[p+"ffn_down.weight"] = next(e * in)
		raw[p+"ffn_down.bias"] = next(e)
	}
	return raw
}

// syntheticQwenMMProj writes the miniature Qwen2.5-VL mmproj GGUF and returns
// its path together with the raw stored tensor values.
func syntheticQwenMMProj(t *testing.T, temporal int, mutate func(map[string]any)) (string, map[string][]float32) {
	t.Helper()
	c := tinyQwenCfg()
	meta := map[string]any{
		"general.architecture":                     "clip",
		"general.alignment":                        uint64(32),
		"clip.projector_type":                      "qwen2.5vl_merger",
		"clip.use_silu":                            true,
		"clip.has_vision_encoder":                  true,
		"clip.vision.embedding_length":             uint32(c.EmbeddingDim),
		"clip.vision.block_count":                  uint32(c.Depth),
		"clip.vision.attention.head_count":         uint32(c.NumHeads),
		"clip.vision.feed_forward_length":          uint32(c.InterDim),
		"clip.vision.patch_size":                   uint32(c.PatchSize),
		"clip.vision.projection_dim":               uint32(c.OutHiddenDim),
		"clip.vision.n_wa_pattern":                 uint32(c.WAPattern),
		"clip.vision.attention.layer_norm_epsilon": float32(1e-6),
	}
	if mutate != nil {
		mutate(meta)
	}
	raw := tinyQwenRaw(temporal)
	var tensors []testTensorInfo
	for name, vals := range raw {
		data := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
		}
		tensors = append(tensors, testTensorInfo{Name: name, Dims: []uint64{uint64(len(vals))}, Type: 0, Data: data})
	}
	path := filepath.Join(t.TempDir(), "mmproj-qwen.gguf")
	require.NoError(t, os.WriteFile(path, createTestGGUF(t, meta, tensors), 0o644))
	return path, raw
}

// openGGUFReader parses a GGUF file and closes it on cleanup.
func openGGUFReader(t *testing.T, path string) *gguf.Reader {
	t.Helper()
	r, err := gguf.ParseFileWithDirectDisk(path, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// tinyQwenCanonical returns the canonical (HF-named) tensors for the miniature
// tower, ready to feed LoadQwen25VLVisionWeights through a mockTensorProvider.
func tinyQwenCanonical(temporal int) *mockTensorProvider {
	c := tinyQwenCfg()
	raw := tinyQwenRaw(temporal)
	t := map[string][]float32{}
	patch := raw["v.patch_embd.weight"]
	if temporal == 2 {
		out, _ := qwen25VLPatchEmbedTransform(c.EmbeddingDim, c.PatchSize)([][]float32{patch, raw["v.patch_embd.weight.1"]}, nil)
		t["visual.patch_embed.proj.weight"] = out
	} else {
		t["visual.patch_embed.proj.weight"] = patch
	}
	t["visual.merger.ln_q.weight"] = raw["v.post_ln.weight"]
	t["visual.merger.mlp.0.weight"] = raw["mm.0.weight"]
	t["visual.merger.mlp.0.bias"] = raw["mm.0.bias"]
	t["visual.merger.mlp.2.weight"] = raw["mm.2.weight"]
	t["visual.merger.mlp.2.bias"] = raw["mm.2.bias"]
	for l := 0; l < c.Depth; l++ {
		s, d := fmt.Sprintf("v.blk.%d.", l), fmt.Sprintf("visual.blocks.%d.", l)
		for _, suffix := range []string{"weight", "bias"} {
			qkv := append(append(append([]float32{}, raw[s+"attn_q."+suffix]...), raw[s+"attn_k."+suffix]...), raw[s+"attn_v."+suffix]...)
			t[d+"attn.qkv."+suffix] = qkv
			t[d+"attn.proj."+suffix] = raw[s+"attn_out."+suffix]
			t[d+"mlp.gate_proj."+suffix] = raw[s+"ffn_gate."+suffix]
			t[d+"mlp.up_proj."+suffix] = raw[s+"ffn_up."+suffix]
			t[d+"mlp.down_proj."+suffix] = raw[s+"ffn_down."+suffix]
		}
		t[d+"norm1.weight"] = raw[s+"ln1.weight"]
		t[d+"norm2.weight"] = raw[s+"ln2.weight"]
	}
	return &mockTensorProvider{tensors: t}
}

// emptyGPUContext is a GPUContext with no driver, so every allocation fails.
func emptyGPUContext() core.GPUContext { return core.GPUContext{} }

// synthPCM returns n samples of a deterministic 440 Hz tone at 16 kHz.
func synthPCM(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(0.5 * math.Sin(2*math.Pi*440*float64(i)/16000))
	}
	return out
}

// allFinite reports whether every value is neither NaN nor infinite.
func allFinite(vals []float32) bool {
	for _, v := range vals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return false
		}
	}
	return true
}

// tinyGemma4AudioSpec is a miniature Gemma 4 audio tower spec that runs in
// milliseconds on CPU: one conformer block, 2 heads of 4 dims, 2-channel conv
// stem, the real 128 mel bins and the real attention window (chunk 12, left 13).
func tinyGemma4AudioSpec() *Gemma4AudioSpec {
	return &Gemma4AudioSpec{
		HiddenDim: 8, NumLayers: 1, NumHeads: 2, HeadDim: 4, IntermediateSize: 32,
		NumMelBins: Gemma4AudioMelBins, ConvKernelSize: 3, OutputDim: 4, LLMHiddenDim: 6,
		RMSNormEps:   1e-6,
		ConvChannels: [2]int{2, 2},
		ChunkSize:    gemma4AudioChunkSize, ContextLeft: gemma4AudioContextLeft,
		LogitCap: gemma4AudioLogitCap, ResidualWeight: gemma4AudioResidualWeight, GradClip: gemma4AudioGradClip,
	}
}

// tinyGemma4AudioProvider builds a complete synthetic audio checkpoint (canonical
// HF names) for spec. With clipped, every clippable linear also carries finite
// calibration scalars (input in [-3, 3], output in [-4, 4]).
func tinyGemma4AudioProvider(spec *Gemma4AudioSpec, clipped bool) *mockTensorProvider {
	h, o, inter := spec.HiddenDim, spec.OutputDim, spec.IntermediateSize
	ch0, ch1 := spec.ConvChannels[0], spec.ConvChannels[1]
	w2 := ((Gemma4AudioMelBins+2-3)/2+1+2-3)/2 + 1
	tensors := map[string][]float32{}
	seed := 0
	put := func(name string, n int) {
		seed++
		tensors[name] = detVals(n, seed)
	}
	// norm weights are centred on 1 so activations keep their scale
	norm := func(name string, n int) {
		seed++
		v := detVals(n, seed)
		for i := range v {
			v[i] = 1 + v[i]*0.2
		}
		tensors[name] = v
	}
	sub := "model.audio_tower.subsample_conv_projection."
	put(sub+"layer0.conv.weight", ch0*3*3)
	norm(sub+"layer0.norm.weight", ch0)
	put(sub+"layer1.conv.weight", ch1*ch0*3*3)
	norm(sub+"layer1.norm.weight", ch1)
	put(sub+"input_proj_linear.weight", h*w2*ch1)
	lin := func(prefix string, out, in int) {
		put(prefix+".linear.weight", out*in)
		if clipped {
			tensors[prefix+".input_min"] = []float32{-3}
			tensors[prefix+".input_max"] = []float32{3}
			tensors[prefix+".output_min"] = []float32{-4}
			tensors[prefix+".output_max"] = []float32{4}
		}
	}
	for l := 0; l < spec.NumLayers; l++ {
		lp := fmt.Sprintf("model.audio_tower.layers.%d.", l)
		for _, f := range []string{"feed_forward1.", "feed_forward2."} {
			norm(lp+f+"pre_layer_norm.weight", h)
			norm(lp+f+"post_layer_norm.weight", h)
			lin(lp+f+"ffw_layer_1", inter, h)
			lin(lp+f+"ffw_layer_2", h, inter)
		}
		norm(lp+"norm_pre_attn.weight", h)
		norm(lp+"norm_post_attn.weight", h)
		norm(lp+"norm_out.weight", h)
		for _, n := range []string{"q_proj", "k_proj", "v_proj", "post"} {
			lin(lp+"self_attn."+n, h, h)
		}
		put(lp+"self_attn.relative_k_proj.weight", h*h)
		put(lp+"self_attn.per_dim_scale", spec.HeadDim)
		norm(lp+"lconv1d.pre_layer_norm.weight", h)
		norm(lp+"lconv1d.conv_norm.weight", h)
		lin(lp+"lconv1d.linear_start", 2*h, h)
		lin(lp+"lconv1d.linear_end", h, h)
		put(lp+"lconv1d.depthwise_conv1d.weight", h*spec.ConvKernelSize)
	}
	put("model.audio_tower.output_proj.weight", o*h)
	put("model.audio_tower.output_proj.bias", o)
	put("model.embed_audio.embedding_projection.weight", spec.LLMHiddenDim*o)
	return &mockTensorProvider{tensors: tensors}
}

// refGemma4FFT is an in-place iterative radix-2 complex FFT (len power of two),
// part of the host CPU oracle refGemma4AudioMel.
func refGemma4FFT(x []complex128) {
	n := len(x)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}
	for l := 2; l <= n; l <<= 1 {
		w := cmplx.Rect(1, -2*math.Pi/float64(l))
		for i := 0; i < n; i += l {
			wn := complex(1, 0)
			for k := 0; k < l/2; k++ {
				u, v := x[i+k], x[i+k+l/2]*wn
				x[i+k], x[i+k+l/2] = u+v, u-v
				wn *= w
			}
		}
	}
}

// refGemma4AudioMel is the float64 host implementation of the Gemma 4 audio
// front end (semicausal periodic-Hann STFT, FFT magnitude, HTK mel filterbank,
// log(mel + floor)) that production used before the front end moved onto the
// GPU. It is kept ONLY as the CPU oracle for the device implementation
// (Gemma4AudioEncoder.Mel). Returns [numFrames*128] row-major and the number
// of valid frames.
func refGemma4AudioMel(pcm []float32, sampleRate int) ([]float32, int) {
	if sampleRate != gemma4AudioSampleRate && sampleRate > 0 {
		pcm = resampleLinearRef(pcm, sampleRate, gemma4AudioSampleRate)
	}
	if len(pcm) > gemma4AudioMaxSamples {
		pcm = pcm[:gemma4AudioMaxSamples]
	}
	nf := gemma4AudioNumFrames(len(pcm))
	if nf == 0 {
		return nil, 0
	}
	numBins := gemma4AudioFFT/2 + 1
	fb := gemma4MelFilters(numBins, Gemma4AudioMelBins, 0, 8000, gemma4AudioSampleRate)
	win := make([]float64, gemma4AudioFrameLen)
	for n := range win {
		win[n] = float64(float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(n)/float64(gemma4AudioFrameLen))))
	}
	pad := gemma4AudioFrameLen / 2
	out := make([]float32, nf*Gemma4AudioMelBins)
	buf := make([]complex128, gemma4AudioFFT)
	mag := make([]float64, numBins)
	for i := 0; i < nf; i++ {
		for k := range buf {
			buf[k] = 0
		}
		for n := 0; n < gemma4AudioFrameLen; n++ {
			idx := i*gemma4AudioHop + n - pad // left semicausal zero padding
			if idx >= 0 && idx < len(pcm) {
				buf[n] = complex(float64(pcm[idx])*win[n], 0)
			}
		}
		refGemma4FFT(buf)
		for b := 0; b < numBins; b++ {
			mag[b] = cmplx.Abs(buf[b])
		}
		for m := 0; m < Gemma4AudioMelBins; m++ {
			s := 0.0
			for b := 0; b < numBins; b++ {
				s += mag[b] * fb[b][m]
			}
			out[i*Gemma4AudioMelBins+m] = float32(math.Log(s + gemma4AudioMelFloor))
		}
	}
	return out, nf
}

// resampleLinearRef is the host linear-interpolation resampler that production
// used before resampling moved onto the GPU (media/audio.Resample). It is kept
// ONLY as the CPU oracle for the device implementation.
func resampleLinearRef(input []float32, fromRate, toRate int) []float32 {
	if fromRate == toRate || len(input) == 0 {
		return input
	}
	ratio := float64(fromRate) / float64(toRate)
	outputLen := int(float64(len(input)) / ratio)
	output := make([]float32, outputLen)
	for i := 0; i < outputLen; i++ {
		srcIdx := float64(i) * ratio
		idx0 := int(srcIdx)
		idx1 := idx0 + 1
		if idx1 >= len(input) {
			idx1 = len(input) - 1
		}
		frac := float32(srcIdx - float64(idx0))
		output[i] = input[idx0]*(1.0-frac) + input[idx1]*frac
	}
	return output
}

// allocatedMemoryProbe opens a long-lived device handle and returns its view of the device memory in use. A runner's own driver cannot
// serve: it is released in the runner's Close, before the memory after Close is read.
func allocatedMemoryProbe(t *testing.T) backend.AllocatedMemoryReporter {
	t.Helper()
	probe, err := gpuer.New(gpuer.PLATFORM_AUTO)
	require.NoError(t, err)
	t.Cleanup(func() { _ = probe.Close() })
	mr, ok := probe.Driver.(backend.AllocatedMemoryReporter)
	if !ok {
		t.Skipf("driver %T reports no allocated device memory", probe.Driver)
	}
	return mr
}
