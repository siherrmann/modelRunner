package extract

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// Shared test helpers for the extract package (helpers only, no Test funcs).

// newCPUCtx returns a CPU driver context and math engine.
func newCPUCtx(t *testing.T) (backend.DriverContext, backend.MathEngine) {
	t.Helper()
	ctx, eng, _ := newTestGPU(t)
	return ctx, eng
}

// newTestGPU returns a CPU driver context, math engine and driver.
func newTestGPU(t *testing.T) (backend.DriverContext, backend.MathEngine, backend.GPUDriver) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	eng := cpumath.NewMathEngine(d)
	t.Cleanup(func() { _ = eng.Close() })
	return backend.DriverContext{Driver: d}, eng, d
}

type fullRef struct {
	Text                        string          `json:"text"`
	Labels                      []string        `json:"labels"`
	InputIDs                    [][]int32       `json:"input_ids"`
	WordsMask                   [][]int32       `json:"words_mask"`
	TextLengths                 [][]int         `json:"text_lengths"`
	TokenEmbeds                 [][][]float32   `json:"token_embeds"`
	PromptsEmbeddingRaw         [][][]float32   `json:"prompts_embedding_raw"`
	PromptsEmbeddingTransformed [][][]float32   `json:"prompts_embedding_transformed"`
	WordsEmbeddingBeforeRNN     [][][]float32   `json:"words_embedding_before_rnn"`
	WordsEmbeddingAfterRNN      [][][]float32   `json:"words_embedding_after_rnn"`
	SpanRep                     [][][][]float32 `json:"span_rep"`
	Scores                      [][][][]float32 `json:"scores"`
	Entities                    []struct {
		Start int     `json:"start"`
		End   int     `json:"end"`
		Text  string  `json:"text"`
		Label string  `json:"label"`
		Score float64 `json:"score"`
	} `json:"entities"`
}

// GRAPHER_MODELS is the folder of the extraction checkpoints in the repository's .cache folder, seen from this package.
const GRAPHER_MODELS = "../../../.cache/grapher-models/"

// grapherModel returns the checkpoint folder name in GRAPHER_MODELS. It skips the calling test unless CODER_E2E=1 (a real
// checkpoint is loaded) and when the checkpoint is missing.
func grapherModel(t *testing.T, name string) string {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoint: set CODER_E2E=1")
	}
	dir := GRAPHER_MODELS + name
	if _, err := os.Stat(dir + "/model.safetensors"); err != nil {
		t.Skipf("no checkpoint at %s: %v", dir, err)
	}
	return dir
}

// requireCheckpoint returns the gliner-small-v2.1 checkpoint, see grapherModel.
func requireCheckpoint(t *testing.T) string {
	t.Helper()
	return grapherModel(t, "gliner-small-v2.1")
}

func loadFullRef(t *testing.T, dir string) fullRef {
	t.Helper()
	data, err := os.ReadFile(dir + "/full_reference.json")
	require.NoError(t, err)
	var ref fullRef
	require.NoError(t, json.Unmarshal(data, &ref))
	return ref
}

func maxDiff2D(got []float32, want [][]float32) float32 {
	var flat []float32
	for _, row := range want {
		flat = append(flat, row...)
	}
	return maxDiffFlat(got, flat)
}

func maxDiffFlat(got, want []float32) float32 {
	var m float32
	n := len(got)
	if len(want) < n {
		n = len(want)
	}
	for i := 0; i < n; i++ {
		d := got[i] - want[i]
		if d < 0 {
			d = -d
		}
		if d > m {
			m = d
		}
	}
	return m
}

type glirelRef struct {
	Text   string   `json:"text"`
	NER    [][]any  `json:"ner"`
	Labels []string `json:"labels"`
	Result []struct {
		HeadPos [2]int  `json:"head_pos"`
		TailPos [2]int  `json:"tail_pos"`
		Label   string  `json:"label"`
		Score   float64 `json:"score"`
	} `json:"result"`

	Tokens            []string      `json:"tokens"`
	PromptRepLayerIn  [][][]float32 `json:"prompt_rep_layer_in"`
	PromptRepLayerOut [][][]float32 `json:"prompt_rep_layer_out"`
	RNNIn             [][][]float32 `json:"rnn_in"`
	RNNOut            [][][]float32 `json:"rnn_out"`
	SpanMarkerOutIn   [][][]float32 `json:"span_marker_out_in"`
	SpanMarkerOutOut  [][][]float32 `json:"span_marker_out_out"`
	RelMarkerOutIn    [][][]float32 `json:"rel_marker_out_in"`
	RelMarkerOutOut   [][][]float32 `json:"rel_marker_out_out"`
	ScorerIn0         [][][]float32 `json:"scorer_in0"`
	ScorerIn1         [][][]float32 `json:"scorer_in1"`
	ScorerOut         [][][]float32 `json:"scorer_out"`
}

// requireGlirelCheckpoint returns the glirel-beta checkpoint, see grapherModel.
func requireGlirelCheckpoint(t *testing.T) string {
	t.Helper()
	return grapherModel(t, "glirel-beta")
}

type relationRef struct {
	Text           string     `json:"text"`
	Relations      []string   `json:"relations"`
	EntitiesLabels []string   `json:"entities_labels"`
	RelationLabels [][]string `json:"relation_labels"`
	Prompt         string     `json:"prompt"`
	FinalResults   [][]struct {
		Source   string  `json:"source"`
		Relation string  `json:"relation"`
		Target   string  `json:"target"`
		Score    float64 `json:"score"`
	} `json:"final_results"`
}

func identityGPUMLP(t *testing.T, drv backend.GPUDriver, dim int) gpuMLP {
	t.Helper()
	w1 := make([]float32, dim*dim)
	for i := 0; i < dim; i++ {
		w1[i*dim+i] = 1
	}
	dW1, err := uploadFloat32(drv, w1)
	require.NoError(t, err)
	dB1, err := uploadFloat32(drv, make([]float32, dim))
	require.NoError(t, err)
	dW2, err := uploadFloat32(drv, w1)
	require.NoError(t, err)
	dB2, err := uploadFloat32(drv, make([]float32, dim))
	require.NoError(t, err)
	return gpuMLP{dW1: dW1, dB1: dB1, dW2: dW2, dB2: dB2, InDim: dim, MidDim: dim, OutDim: dim}
}

// TODO: add comment
func pickGPUMLP(t *testing.T, drv backend.GPUDriver, hidden int) gpuMLP {
	t.Helper()
	in := 2 * hidden
	w1 := make([]float32, in*in)
	for i := 0; i < in; i++ {
		w1[i*in+i] = 1
	}
	w2 := make([]float32, hidden*in)
	w2[0*in+0] = 1
	w2[1*in+hidden] = 1

	dW1, err := uploadFloat32(drv, w1)
	require.NoError(t, err)
	dB1, err := uploadFloat32(drv, make([]float32, in))
	require.NoError(t, err)
	dW2, err := uploadFloat32(drv, w2)
	require.NoError(t, err)
	dB2, err := uploadFloat32(drv, make([]float32, hidden))
	require.NoError(t, err)
	return gpuMLP{dW1: dW1, dB1: dB1, dW2: dW2, dB2: dB2, InDim: in, MidDim: in, OutDim: hidden}
}

// Synthetic GLiNER / GLiREL checkpoints: a tiny pseudo-random one-layer DeBERTa-v2
// encoder (relative attention, like every real GLiNER / GLiREL checkpoint, so the real LoadFromHFDirectory path and the packed
// encoder run) plus the GLiNER/GLiREL head tensors, all written to a temp dir. The weights are meaningless, so
// tests on top of them check structure and invariants, not predictions.
const (
	synthHidden    = 8
	synthInter     = 16
	synthMaxPos    = 32
	synthGlinerDim = 4
	synthMaxWidth  = 3
	synthClassTok  = 4 // [MASK]: used as the <<ENT>> / <<REL>> marker id
	synthSepTok    = 0 // [PAD]: used as the <<SEP>> marker id
)

// synthVocab has multi-piece words ("worlds" -> "world" + "##s").
var synthVocab = []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "foo", "bar", "the", "a", "an", "##s", "##ing", "berlin", "in"}

type synthTensor struct {
	Dtype string
	Shape []uint64
	Raw   []byte
}

type synthTensors map[string]synthTensor

var synthSeed float64

// add registers a pseudo-random F32 tensor of the given shape.
func (m synthTensors) add(name string, shape ...int) {
	n := 1
	sh := make([]uint64, len(shape))
	for i, s := range shape {
		n *= s
		sh[i] = uint64(s)
	}
	synthSeed++
	raw := make([]byte, n*4)
	for i := 0; i < n; i++ {
		v := float32(0.5 * math.Sin(float64(i)*12.9898+synthSeed*78.233))
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	m[name] = synthTensor{Dtype: "F32", Shape: sh, Raw: raw}
}

// addOnes registers an all-ones F32 tensor (LayerNorm scales).
func (m synthTensors) addOnes(name string, n int) {
	raw := make([]byte, n*4)
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(1))
	}
	m[name] = synthTensor{Dtype: "F32", Shape: []uint64{uint64(n)}, Raw: raw}
}

// addMLP registers the Linear/ReLU/Dropout/Linear block (indices 0 and 3).
func (m synthTensors) addMLP(prefix string, in, mid, out int) {
	m.add(prefix+".0.weight", mid, in)
	m.add(prefix+".0.bias", mid)
	m.add(prefix+".3.weight", out, mid)
	m.add(prefix+".3.bias", out)
}

// addLSTM registers one bidirectional single-layer LSTM.
func (m synthTensors) addLSTM(in, hidden int) {
	for _, suffix := range []string{"", "_reverse"} {
		m.add("rnn.lstm.weight_ih_l0"+suffix, 4*hidden, in)
		m.add("rnn.lstm.weight_hh_l0"+suffix, 4*hidden, hidden)
		m.add("rnn.lstm.bias_ih_l0"+suffix, 4*hidden)
		m.add("rnn.lstm.bias_hh_l0"+suffix, 4*hidden)
	}
}

// synthBuckets is the relative position bucket count of the synthetic DeBERTa encoder (the rel_embeddings table has 2x rows).
const synthBuckets = 4

// addBert registers the one-layer DeBERTa-v2 encoder tensors (no absolute positions, no token types, shared relative table).
func (m synthTensors) addBert() {
	h, inter, vocab := synthHidden, synthInter, len(synthVocab)
	m.add("bert.embeddings.word_embeddings.weight", vocab, h)
	m.addOnes("bert.embeddings.LayerNorm.weight", h)
	m.add("bert.embeddings.LayerNorm.bias", h)
	m.add("bert.encoder.rel_embeddings.weight", 2*synthBuckets, h)
	m.addOnes("bert.encoder.LayerNorm.weight", h)
	m.add("bert.encoder.LayerNorm.bias", h)
	m.add("bert.encoder.layer.0.attention.self.query_proj.weight", h, h)
	m.add("bert.encoder.layer.0.attention.self.query_proj.bias", h)
	m.add("bert.encoder.layer.0.attention.self.key_proj.weight", h, h)
	m.add("bert.encoder.layer.0.attention.self.key_proj.bias", h)
	m.add("bert.encoder.layer.0.attention.self.value_proj.weight", h, h)
	m.add("bert.encoder.layer.0.attention.self.value_proj.bias", h)
	m.add("bert.encoder.layer.0.attention.output.dense.weight", h, h)
	m.addOnes("bert.encoder.layer.0.attention.output.LayerNorm.weight", h)
	m.add("bert.encoder.layer.0.attention.output.LayerNorm.bias", h)
	m.add("bert.encoder.layer.0.intermediate.dense.weight", inter, h)
	m.add("bert.encoder.layer.0.output.dense.weight", h, inter)
	m.addOnes("bert.encoder.layer.0.output.LayerNorm.weight", h)
	m.add("bert.encoder.layer.0.output.LayerNorm.bias", h)
}

// writeSynthDir writes tensors plus config.json / vocab.txt /
// tokenizer_config.json / the named companion config into a fresh temp dir.
func writeSynthDir(t *testing.T, tensors synthTensors, extraName string, extra map[string]any) string {
	t.Helper()
	dir := t.TempDir()

	header := make(map[string]any)
	var data []byte
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		tn := tensors[name]
		start := uint64(len(data))
		data = append(data, tn.Raw...)
		header[name] = safetensors.SafetensorMeta{Dtype: tn.Dtype, Shape: tn.Shape, DataOffsets: []uint64{start, uint64(len(data))}}
	}
	hj, err := json.Marshal(header)
	require.NoError(t, err)
	buf := make([]byte, 8+len(hj)+len(data))
	binary.LittleEndian.PutUint64(buf[0:8], uint64(len(hj)))
	copy(buf[8:], hj)
	copy(buf[8+len(hj):], data)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644))

	cfg, err := json.Marshal(map[string]any{
		"model_type": "deberta-v2", "architectures": []string{"DebertaV2Model"},
		"hidden_size": synthHidden, "num_hidden_layers": 1, "num_attention_heads": 2,
		"intermediate_size": synthInter, "vocab_size": len(synthVocab),
		"max_position_embeddings": synthMaxPos, "type_vocab_size": 0, "layer_norm_eps": 1e-7,
		"relative_attention": true, "position_buckets": synthBuckets, "pos_att_type": "p2c|c2p", "share_att_key": true,
		"norm_rel_ebd": "layer_norm", "position_biased_input": false,
	})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "vocab.txt"), []byte(strings.Join(synthVocab, "\n")+"\n"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), []byte(`{"do_lower_case": true}`), 0o644))

	if extra != nil {
		eb, err := json.Marshal(extra)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(filepath.Join(dir, extraName), eb, 0o644))
	}
	return dir
}

// synthGlinerTensors returns the BERT + GLiNER head tensors.
func synthGlinerTensors() synthTensors {
	m := synthTensors{}
	g := synthGlinerDim
	m.addBert()
	m.add("token_rep_layer.projection.weight", g, synthHidden)
	m.add("token_rep_layer.projection.bias", g)
	m.addMLP("span_rep_layer.span_rep_layer.project_start", g, 4*g, g)
	m.addMLP("span_rep_layer.span_rep_layer.project_end", g, 4*g, g)
	m.addMLP("span_rep_layer.span_rep_layer.out_project", 2*g, 4*g, g)
	m.addMLP("prompt_rep_layer", g, 4*g, g)
	m.addLSTM(g, g/2)
	return m
}

// synthGlirelTensors returns the BERT + GLiREL head tensors.
func synthGlirelTensors() synthTensors {
	m := synthTensors{}
	g := synthGlinerDim
	m.addBert()
	m.add("token_rep_layer.projection.weight", g, synthHidden)
	m.add("token_rep_layer.projection.bias", g)
	m.addMLP("prompt_rep_layer", g, 4*g, g)
	m.addMLP("span_rep_layer.rel_rep_layer.span_marker.project_start", g, 4*g, g)
	m.addMLP("span_rep_layer.rel_rep_layer.span_marker.project_end", g, 4*g, g)
	m.addMLP("span_rep_layer.rel_rep_layer.span_marker.out_project", 2*g, 4*g, g)
	m.addMLP("span_rep_layer.rel_rep_layer.out_project", 2*g, 4*g, g)
	m.addLSTM(g, g/2)
	return m
}

// synthGlinerDir writes a complete synthetic GLiNER checkpoint directory.
func synthGlinerDir(t *testing.T) string {
	t.Helper()
	return writeSynthDir(t, synthGlinerTensors(), "gliner_extra_config.json", map[string]any{
		"class_token_index": synthClassTok, "sep_marker_index": synthSepTok,
		"gliner_hidden_size": synthGlinerDim, "max_width": synthMaxWidth,
	})
}

// synthGlirelDir writes a complete synthetic GLiREL checkpoint directory.
func synthGlirelDir(t *testing.T) string {
	t.Helper()
	return writeSynthDir(t, synthGlirelTensors(), "glirel_extra_config.json", map[string]any{
		"rel_token_index": synthClassTok, "sep_marker_index": synthSepTok,
		"glirel_hidden_size": synthGlinerDim,
	})
}

// loadSynthGliner loads the synthetic GLiNER checkpoint on the CPU backend.
func loadSynthGliner(t *testing.T) *LoadedGliner {
	t.Helper()
	ctx, eng := newCPUCtx(t)
	g, err := LoadGliner(ctx, eng, synthGlinerDir(t))
	require.NoError(t, err)
	t.Cleanup(g.Close)
	return g
}

// loadSynthGlirel loads the synthetic GLiREL checkpoint on the CPU backend.
func loadSynthGlirel(t *testing.T) *LoadedGlirel {
	t.Helper()
	ctx, eng := newCPUCtx(t)
	g, err := LoadGlirel(ctx, eng, synthGlirelDir(t))
	require.NoError(t, err)
	t.Cleanup(g.Close)
	return g
}
