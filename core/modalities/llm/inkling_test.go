package llm

// End-to-end tests of the Inkling 2 family (inkling2_loop) on a toy checkpoint with the real topology: relative-
// position bias with per-query sinks, L2-clipped Q/K/R, the log-scaled positions of the full-attention layers,
// gamma-less V norm, causal short convolutions (with input-dependent taps on the full layers) carrying their history
// across calls, block attention residuals (depth mixes), a looped core with message controllers, sigmoid top-k
// routing with a selection bias and SiTU experts, the final logit softcap and a padded vocabulary. The reference is
// a float64 forward pass written from llama.cpp's src/models/inkling2.cpp / inkling2-loop.cpp straight from the
// checkpoint's tensors (no shared code with the engine).

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
)

const (
	ikH       = 64
	ikHeads   = 4
	ikKV      = 2
	ikHD      = 32
	ikRel     = 8
	ikExtent  = 8 // relative extent of the full layers
	ikWindow  = 4 // sliding window (and relative extent) of the SWA layers
	ikConv    = 4
	ikRank    = 8
	ikFF      = 32
	ikVocab   = 32
	ikPadded  = 40
	ikQKClip  = 3.0
	ikRelClip = 2.0
	ikFloor   = 4
	ikAlpha   = 0.5
	ikBeta    = 1.0
	ikLinBeta = 1.5
	ikEScale  = 2.5
	ikSoftcap = 5.0
	ikEps     = 1e-6
)

// The toy's loop and mixture shape. Vars, not consts, so a test can give the toy a real checkpoint's structure
// (Inkling 2 Mini: 24 layers, a 6..18 core over three passes, blocks of 6, 128 experts top-8) while the float64
// reference in this file stays the exact oracle for whatever shape is set.
var (
	ikBlock  = 2
	ikLayers = 10
	ikStart  = 2
	ikEnd    = 6
	ikE      = 8
	ikTopK   = 2
)

var ikSWA = []bool{true, false, true, false, true, false, true, false, true, false}

// ikPasses is the loop-core pass count of the toy checkpoint. It is a var, not a const, because at two passes only
// pass 1 is ever a "later" pass and it reads the prelude's own bank; the real checkpoints run three, where pass 2 is
// the first to read a message bank an earlier later-pass wrote. A test overrides it to cover that.
var ikPasses = 2

// ikMat is a dense float64 [rows][k] matrix (an fp32 checkpoint tensor).
type ikMat struct {
	rows, k int
	w       []float64
}

func (m ikMat) matvec(x []float64) []float64 {
	out := make([]float64, m.rows)
	for r := range out {
		var acc float64
		row := m.w[r*m.k : (r+1)*m.k]
		for c, v := range row {
			acc += v * x[c]
		}
		out[r] = acc
	}
	return out
}

type ikLayer struct {
	swa                                   bool
	q, k, v, o, gate, sink, rel, kcp, vcp tfQ4
	attnNorm, qIn, kIn, vIn               []float64
	qClip, relBias, relClip               []float64
	kConv, vConv, postConv, ffnPostConv   []float64
	resQ                                  []float64 // [nq][H], nil on layer 0
	ffnResQ, ffnNorm, probsB              []float64
	router                                ikMat
	gu, dn                                []tfQ4
	msgQ                                  []float64 // [4][H] (looped layers)
	ctrlDown, ctrlGain, ctrlForget        [4]ikMat
}

type ikModel struct {
	embd, tokNorm, outNorm, outResQ []float64
	out                             tfQ4
	layers                          []ikLayer
	lastHidden                      [][]float64 // the head input of every position of the last forward
	kvQ8                            bool        // K/V pass through a q8_0 cache (fp32 block scale), as the engine's q8_0 KV pool
	// visitLimit > 0 stops the forward after that many layer visits and takes the head input there, as the engine's
	// graphs.LayerLimit does (inkling2.go cuts its visit list to the same prefix). It makes this reference the exact
	// oracle of a truncated forward, which is what lets a bisect name the first visit whose activations drift.
	visitLimit int
}

// ikQ8Row rounds a K or V row through q8_0 blocks of 32 values with an fp32 scale amax/127 (the KV pool format).
func ikQ8Row(x []float64) {
	for b := 0; b+32 <= len(x); b += 32 {
		var amax float32
		for _, v := range x[b : b+32] {
			amax = max(amax, float32(math.Abs(float64(float32(v)))))
		}
		scale := amax / 127
		var inv float32
		if scale > 0 {
			inv = 1 / scale
		}
		for i := b; i < b+32; i++ {
			q := min(max(int(math.Round(float64(float32(x[i])*inv))), -127), 127)
			x[i] = float64(float32(q) * scale)
		}
	}
}

func writeTinyInklingGGUF(t *testing.T, seed int64) (string, *ikModel) {
	t.Helper()
	rng := rand.New(rand.NewSource(seed))
	f32s := func(n int, scale, offset float64) ([]byte, []float64) {
		b := make([]byte, n*4)
		v := make([]float64, n)
		for i := range v {
			f := float32(rng.NormFloat64()*scale + offset)
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(f))
			v[i] = float64(f)
		}
		return b, v
	}
	// q4 draws a Q4_1 matrix whose values have roughly the given standard deviation.
	q4 := func(rows, k int, std float64) ([]byte, tfQ4) {
		nb := k / 32
		data := make([]byte, rows*nb*20)
		for i := 0; i < rows*nb; i++ {
			d := float32(std * (0.25 + 0.2*rng.Float64()))
			m := -7.5*d + float32(rng.NormFloat64()*std*0.05)
			binary.LittleEndian.PutUint16(data[i*20:], f32ToHalf(d))
			binary.LittleEndian.PutUint16(data[i*20+2:], f32ToHalf(m))
			for j := 0; j < 16; j++ {
				data[i*20+4+j] = byte(rng.Intn(256))
			}
		}
		return data, tfQ4{rows: rows, k: k, data: data}
	}
	type tensor = struct {
		Name string
		Dims []uint64
		Type uint32
		Data []byte
	}
	var tensors []tensor
	add := func(name string, dims []uint64, typ uint32, data []byte) {
		tensors = append(tensors, tensor{name, dims, typ, data})
	}
	m := &ikModel{}
	var b []byte
	b, m.embd = f32s(ikPadded*ikH, 0.8, 0)
	add("token_embd.weight", []uint64{ikH, ikPadded}, 0, b)
	b, m.tokNorm = f32s(ikH, 0.1, 1)
	add("token_embd_norm.weight", []uint64{ikH}, 0, b)
	b, m.outNorm = f32s(ikH, 0.1, 1)
	add("output_norm.weight", []uint64{ikH}, 0, b)
	b, m.outResQ = f32s(ikH, 1.0, 0)
	add("output_res_query.weight", []uint64{ikH}, 0, b)
	b, m.out = q4(ikPadded, ikH, 0.3)
	add("output.weight", []uint64{ikH, ikPadded}, 3, b)

	inv := 1 / math.Sqrt(ikH)
	for l := 0; l < ikLayers; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		L := ikLayer{swa: ikSWA[l]}
		extent := ikExtent
		if L.swa {
			extent = ikWindow
		}
		b, L.q = q4(ikHeads*ikHD, ikH, 2*inv)
		add(p+"attn_q.weight", []uint64{ikH, ikHeads * ikHD}, 3, b)
		b, L.k = q4(ikKV*ikHD, ikH, 2*inv)
		add(p+"attn_k.weight", []uint64{ikH, ikKV * ikHD}, 3, b)
		b, L.v = q4(ikKV*ikHD, ikH, 2*inv)
		add(p+"attn_v.weight", []uint64{ikH, ikKV * ikHD}, 3, b)
		b, L.o = q4(ikH, ikHeads*ikHD, 2/math.Sqrt(ikHeads*ikHD))
		add(p+"attn_output.weight", []uint64{ikHeads * ikHD, ikH}, 3, b)
		b, L.gate = q4(ikHeads*ikHD, ikH, 2*inv)
		add(p+"attn_gate.weight", []uint64{ikH, ikHeads * ikHD}, 3, b)
		b, L.sink = q4(ikHeads, ikH, inv)
		add(p+"attn_sink_proj.weight", []uint64{ikH, ikHeads}, 3, b)
		b, L.rel = q4(ikHeads*ikRel, ikH, 2*inv)
		add(p+"attn_rel.weight", []uint64{ikH, ikRel * ikHeads}, 3, b)
		b, L.relBias = f32s(extent*ikRel, 1.0, 0)
		add(p+"attn_rel_bias.weight", []uint64{ikRel, uint64(extent)}, 0, b)
		b, L.qClip = f32s(ikHeads*ikHD, 0.3, 1)
		add(p+"attn_q_clip.weight", []uint64{ikHD, ikHeads}, 0, b)
		b, L.relClip = f32s(ikHeads*ikRel, 0.3, 1)
		add(p+"attn_rel_clip.weight", []uint64{ikRel, ikHeads}, 0, b)
		b, L.kConv = f32s(ikKV*ikHD*ikConv, 0.5, 0)
		add(p+"attn_k_conv.weight", []uint64{ikConv, ikKV * ikHD}, 0, b)
		b, L.vConv = f32s(ikKV*ikHD*ikConv, 0.5, 0)
		add(p+"attn_v_conv.weight", []uint64{ikConv, ikKV * ikHD}, 0, b)
		b, L.postConv = f32s(ikH*ikConv, 0.5, 0)
		add(p+"attn_post_conv.weight", []uint64{ikConv, ikH}, 0, b)
		b, L.ffnPostConv = f32s(ikH*ikConv, 0.5, 0)
		add(p+"ffn_post_conv.weight", []uint64{ikConv, ikH}, 0, b)
		if L.swa {
			b, L.attnNorm = f32s(ikH, 0.1, 1)
			add(p+"attn_norm.weight", []uint64{ikH}, 0, b)
		} else {
			b, L.qIn = f32s(ikH, 0.1, 1)
			add(p+"attn_q_inp_norm.weight", []uint64{ikH}, 0, b)
			b, L.kIn = f32s(ikH, 0.1, 1)
			add(p+"attn_k_inp_norm.weight", []uint64{ikH}, 0, b)
			b, L.vIn = f32s(ikH, 0.1, 1)
			add(p+"attn_v_inp_norm.weight", []uint64{ikH}, 0, b)
			b, L.kcp = q4(ikConv*ikKV, ikH, inv)
			add(p+"attn_k_conv_proj.weight", []uint64{ikH, ikConv * ikKV}, 3, b)
			b, L.vcp = q4(ikConv*ikKV, ikH, inv)
			add(p+"attn_v_conv_proj.weight", []uint64{ikH, ikConv * ikKV}, 3, b)
		}
		if l > 0 {
			nq := 3
			if L.swa {
				nq = 1
			}
			b, L.resQ = f32s(nq*ikH, 1.0, 0)
			add(p+"attn_res_query.weight", []uint64{ikH, uint64(nq)}, 0, b)
		}
		b, L.ffnResQ = f32s(ikH, 1.0, 0)
		add(p+"ffn_res_query.weight", []uint64{ikH}, 0, b)
		b, L.ffnNorm = f32s(ikH, 0.1, 1)
		add(p+"ffn_norm.weight", []uint64{ikH}, 0, b)
		var rw []float64
		b, rw = f32s(ikE*ikH, 0.8, 0)
		L.router = ikMat{ikE, ikH, rw}
		add(p+"ffn_gate_inp.weight", []uint64{ikH, uint64(ikE)}, 0, b)
		b, L.probsB = f32s(ikE, 0.3, 0)
		add(p+"exp_probs_b.bias", []uint64{uint64(ikE)}, 0, b)
		var guAll, dnAll []byte
		for e := 0; e < ikE; e++ {
			g, gq := q4(2*ikFF, ikH, 3*inv)
			d, dq := q4(ikH, ikFF, 1.5/math.Sqrt(ikFF))
			guAll, dnAll = append(guAll, g...), append(dnAll, d...)
			L.gu, L.dn = append(L.gu, gq), append(L.dn, dq)
		}
		add(p+"ffn_gate_up_exps.weight", []uint64{ikH, 2 * ikFF, uint64(ikE)}, 3, guAll)
		add(p+"ffn_down_exps.weight", []uint64{ikFF, ikH, uint64(ikE)}, 3, dnAll)
		if l >= ikStart && l < ikEnd {
			b, L.msgQ = f32s(4*ikH, 1.0, 0)
			add(p+"loop_msg_query.weight", []uint64{ikH, 4}, 0, b)
			for c, name := range []string{"q", "k", "v", "ffn"} {
				var w []float64
				b, w = f32s(ikRank*2*ikH, 1/math.Sqrt(2*ikH), 0)
				L.ctrlDown[c] = ikMat{ikRank, 2 * ikH, w}
				add(p+"loop_"+name+"_ctrl_down.weight", []uint64{2 * ikH, ikRank}, 0, b)
				b, w = f32s(ikH*ikRank, 1/math.Sqrt(ikRank), 0)
				L.ctrlGain[c] = ikMat{ikH, ikRank, w}
				add(p+"loop_"+name+"_ctrl_gain.weight", []uint64{ikRank, ikH}, 0, b)
				b, w = f32s(ikH*ikRank, 1/math.Sqrt(ikRank), 0)
				L.ctrlForget[c] = ikMat{ikH, ikRank, w}
				add(p+"loop_"+name+"_ctrl_forget.weight", []uint64{ikRank, ikH}, 0, b)
			}
		}
		m.layers = append(m.layers, L)
	}

	tokens := make([]string, ikVocab)
	scores := make([]float32, ikVocab)
	for i := range tokens {
		tokens[i] = string(rune('a' + i%26))
		if i >= 26 {
			tokens[i] = "Q" + string(rune('1'+i-26))
		}
	}
	heads, kvHeads := make([]uint32, ikLayers), make([]uint32, ikLayers)
	for i := range heads {
		heads[i], kvHeads[i] = ikHeads, ikKV
	}
	const a = "inkling2_loop."
	meta := map[string]any{
		"general.architecture":                 "inkling2_loop",
		a + "context_length":                   uint32(1024),
		a + "embedding_length":                 uint32(ikH),
		a + "block_count":                      uint32(ikLayers),
		a + "feed_forward_length":              uint32(ikFF),
		a + "attention.head_count":             heads,
		a + "attention.head_count_kv":          kvHeads,
		a + "attention.key_length":             uint32(ikHD),
		a + "attention.value_length":           uint32(ikHD),
		a + "attention.layer_norm_rms_epsilon": float32(ikEps),
		a + "attention.sliding_window":         uint32(ikWindow),
		a + "attention.sliding_window_pattern": ikSWA,
		a + "attention.relative_length":        uint32(ikRel),
		a + "attention.relative_extent":        uint32(ikExtent),
		a + "attention.qk_clip":                float32(ikQKClip),
		a + "attention.relative_clip":          float32(ikRelClip),
		a + "attention.log_scale_floor":        uint32(ikFloor),
		a + "attention.log_scale_alpha":        float32(ikAlpha),
		a + "rope.dimension_count":             uint32(0),
		a + "expert_count":                     uint32(ikE),
		a + "expert_used_count":                uint32(ikTopK),
		a + "expert_feed_forward_length":       uint32(ikFF),
		a + "expert_weights_scale":             float32(ikEScale),
		a + "final_logit_softcapping":          float32(ikSoftcap),
		a + "vocab_size":                       uint32(ikPadded),
		a + "vocab_size_unpadded":              uint32(ikVocab),
		a + "attn_res.block_size":              uint32(ikBlock),
		a + "shortconv.l_cache":                uint32(ikConv),
		a + "activation.situ_beta":             float32(ikBeta),
		a + "activation.situ_linear_beta":      float32(ikLinBeta),
		a + "loop.start":                       uint32(ikStart),
		a + "loop.end":                         uint32(ikEnd),
		a + "loop.count":                       uint32(ikPasses),
		a + "loop.gate_rank":                   uint32(ikRank),
		a + "loop.varying":                     false,
		"tokenizer.ggml.tokens":                tokens,
		"tokenizer.ggml.scores":                scores,
		"tokenizer.ggml.model":                 "gpt2",
		"tokenizer.ggml.pre":                   "inkling2",
		"tokenizer.ggml.eos_token_id":          uint32(100),
		"tokenizer.ggml.eog_token_ids":         []uint32{100},
		"general.alignment":                    uint64(32),
	}
	raw := createTestGGUF(t, meta, tensors)
	path := filepath.Join(t.TempDir(), "tiny-inkling.gguf")
	require.NoError(t, os.WriteFile(path, raw, 0644))
	return path, m
}

// ---- float64 reference forward --------------------------------------------------------------------------------

func ikRMS(x []float64, eps float64) []float64 {
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	inv := 1 / math.Sqrt(ss/float64(len(x))+eps)
	out := make([]float64, len(x))
	for i := range x {
		out[i] = x[i] * inv
	}
	return out
}

func ikNorm(x, w []float64) []float64 {
	out := ikRMS(x, ikEps)
	for i := range out {
		out[i] *= w[i]
	}
	return out
}

// ikClip scales a row to an L2 norm of at most t (after the optional per-channel scale): t*x/max(|x|, t).
func ikClip(x, scale []float64, t float64) []float64 {
	out := append([]float64(nil), x...)
	if scale != nil {
		for i := range out {
			out[i] *= scale[i]
		}
	}
	var ss float64
	for _, v := range out {
		ss += v * v
	}
	den := math.Max(math.Sqrt(ss), t)
	for i := range out {
		out[i] *= t / den
	}
	return out
}

// ikMix is the depth attention: for every position, softmax over the normalized states (blocks, then cur) of
// query.state/sqrt(H), returning the weighted normalized states, one row set per query.
func ikMix(blocks [][][]float64, cur [][]float64, query []float64, nq int) [][][]float64 {
	n := len(cur)
	out := make([][][]float64, nq)
	for j := range out {
		out[j] = make([][]float64, n)
	}
	for i := 0; i < n; i++ {
		var states [][]float64
		for _, b := range blocks {
			states = append(states, ikRMS(b[i], 1e-6))
		}
		states = append(states, ikRMS(cur[i], 1e-6))
		for j := 0; j < nq; j++ {
			q := query[j*ikH : (j+1)*ikH]
			sc := make([]float64, len(states))
			mx := math.Inf(-1)
			for s, st := range states {
				var d float64
				for c := range st {
					d += q[c] * st[c]
				}
				sc[s] = d / math.Sqrt(ikH)
				mx = math.Max(mx, sc[s])
			}
			var den float64
			for s := range sc {
				sc[s] = math.Exp(sc[s] - mx)
				den += sc[s]
			}
			row := make([]float64, ikH)
			for s, st := range states {
				for c := range row {
					row[c] += sc[s] / den * st[c]
				}
			}
			out[j][i] = row
		}
	}
	return out
}

// ikConvolve is the causal short convolution with residual: (x + conv + dyn) / sqrt((dyn ? 2 : 1)*K + 1), the
// inputs before the sequence start being zero.
func ikConvolve(x [][]float64, w []float64, dyn [][]float64) [][]float64 {
	n := len(x)
	C := len(x[0])
	out := make([][]float64, n)
	scale := 1 / math.Sqrt(float64(ikConv+1))
	if dyn != nil {
		scale = 1 / math.Sqrt(float64(2*ikConv+1))
	}
	at := func(p, c int) float64 {
		if p < 0 {
			return 0
		}
		return x[p][c]
	}
	for p := 0; p < n; p++ {
		row := make([]float64, C)
		for c := 0; c < C; c++ {
			acc := x[p][c]
			for k := 0; k < ikConv; k++ {
				acc += w[c*ikConv+k] * at(p-ikConv+1+k, c)
			}
			if dyn != nil {
				heads := len(dyn[p]) / ikConv
				h := c / (C / heads)
				for lag := 0; lag < ikConv; lag++ {
					acc += dyn[p][h*ikConv+lag] * at(p-lag, c)
				}
			}
			row[c] = acc * scale
		}
		out[p] = row
	}
	return out
}

func ikControl(x, msg [][]float64, L *ikLayer, ctrl int) [][]float64 {
	out := make([][]float64, len(x))
	for i := range x {
		g := append(ikRMS(x[i], 1e-6), ikRMS(msg[i], 1e-6)...)
		d := L.ctrlDown[ctrl].matvec(g)
		gain, forget := L.ctrlGain[ctrl].matvec(d), L.ctrlForget[ctrl].matvec(d)
		row := make([]float64, ikH)
		for c := range row {
			row[c] = x[i][c] - math.Tanh(forget[c])*x[i][c] + math.Tanh(gain[c])*msg[i][c]
		}
		out[i] = row
	}
	return out
}

func ikMap(x [][]float64, f func([]float64) []float64) [][]float64 {
	out := make([][]float64, len(x))
	for i := range x {
		out[i] = f(x[i])
	}
	return out
}

// layer is build_layer of inkling2.cpp for the whole sequence.
func (m *ikModel) layer(il, ip int, cur [][]float64, blocks *[][][]float64, msgs [][][]float64) [][]float64 {
	L := &m.layers[il]
	n := len(cur)
	inputs := [3][][]float64{cur, cur, cur}
	if L.resQ != nil {
		nq := 3
		if L.swa {
			nq = 1
		}
		mixed := ikMix(*blocks, cur, L.resQ, nq)
		for j := range inputs {
			if L.swa {
				inputs[j] = mixed[0]
			} else {
				inputs[j] = mixed[j]
			}
		}
	}
	if msgs != nil {
		for j := 0; j < 3; j++ {
			inputs[j] = ikControl(inputs[j], msgs[j], L, j)
		}
	}
	var normed [3][][]float64
	switch {
	case L.swa:
		for j := range normed {
			normed[j] = ikMap(inputs[j], func(r []float64) []float64 { return ikNorm(r, L.attnNorm) })
		}
	default:
		for j, w := range [][]float64{L.qIn, L.kIn, L.vIn} {
			normed[j] = ikMap(inputs[j], func(r []float64) []float64 { return ikNorm(r, w) })
		}
	}
	Q := ikMap(normed[0], L.q.matvec)
	R := ikMap(normed[0], L.rel.matvec)
	sinks := ikMap(normed[0], L.sink.matvec)
	gate := ikMap(normed[0], L.gate.matvec)
	var dynK, dynV [][]float64
	if !L.swa {
		dynK, dynV = ikMap(normed[1], L.kcp.matvec), ikMap(normed[2], L.vcp.matvec)
	}
	K := ikConvolve(ikMap(normed[1], L.k.matvec), L.kConv, dynK)
	V := ikConvolve(ikMap(normed[2], L.v.matvec), L.vConv, dynV)
	for i := 0; i < n; i++ {
		tau := 1.0
		if !L.swa {
			tau = 1 + ikAlpha*math.Log(math.Max(1, float64(i+1)/ikFloor))
		}
		for h := 0; h < ikHeads; h++ {
			q := ikClip(Q[i][h*ikHD:(h+1)*ikHD], L.qClip[h*ikHD:(h+1)*ikHD], ikQKClip)
			r := ikClip(R[i][h*ikRel:(h+1)*ikRel], L.relClip[h*ikRel:(h+1)*ikRel], ikRelClip)
			for d := range q {
				q[d] *= tau
			}
			for d := range r {
				r[d] *= tau
			}
			copy(Q[i][h*ikHD:], q)
			copy(R[i][h*ikRel:], r)
		}
		for h := 0; h < ikKV; h++ {
			copy(K[i][h*ikHD:], ikClip(K[i][h*ikHD:(h+1)*ikHD], nil, ikQKClip))
			copy(V[i][h*ikHD:], ikRMS(V[i][h*ikHD:(h+1)*ikHD], ikEps))
		}
	}
	if m.kvQ8 {
		for i := 0; i < n; i++ {
			ikQ8Row(K[i])
			ikQ8Row(V[i])
		}
	}
	extent := ikExtent
	if L.swa {
		extent = ikWindow
	}
	wo := make([][]float64, n)
	for i := 0; i < n; i++ {
		attn := make([]float64, ikHeads*ikHD)
		lo := 0
		if L.swa && i+1 > ikWindow {
			lo = i + 1 - ikWindow
		}
		for h := 0; h < ikHeads; h++ {
			kvh := h / (ikHeads / ikKV)
			sc := make([]float64, 0, i-lo+1)
			for j := lo; j <= i; j++ {
				var dot float64
				for d := 0; d < ikHD; d++ {
					dot += Q[i][h*ikHD+d] * K[j][kvh*ikHD+d]
				}
				s := dot / math.Sqrt(ikHD)
				if dist := i - j; dist < extent {
					for r := 0; r < ikRel; r++ {
						s += R[i][h*ikRel+r] * L.relBias[dist*ikRel+r]
					}
				}
				sc = append(sc, s)
			}
			t := sinks[i][h]
			mx := t
			for _, v := range sc {
				mx = math.Max(mx, v)
			}
			den := math.Exp(t - mx)
			for k := range sc {
				sc[k] = math.Exp(sc[k] - mx)
				den += sc[k]
			}
			for d := 0; d < ikHD; d++ {
				var acc float64
				for j := lo; j <= i; j++ {
					acc += sc[j-lo] * V[j][kvh*ikHD+d]
				}
				attn[h*ikHD+d] = acc / den / (1 + math.Exp(-gate[i][h*ikHD+d]))
			}
		}
		wo[i] = L.o.matvec(attn)
	}
	ao := ikConvolve(wo, L.postConv, nil)
	if ip%ikBlock == 0 {
		*blocks = append(*blocks, cur)
		cur = ao
	} else {
		next := make([][]float64, n)
		for i := range cur {
			next[i] = make([]float64, ikH)
			for c := range next[i] {
				next[i][c] = cur[i][c] + ao[i][c]
			}
		}
		cur = next
	}
	ffnIn := ikMix(*blocks, cur, L.ffnResQ, 1)[0]
	if msgs != nil {
		ffnIn = ikControl(ffnIn, msgs[3], L, 3)
	}
	moe := make([][]float64, n)
	for i := 0; i < n; i++ {
		h := ikNorm(ffnIn[i], L.ffnNorm)
		logits := L.router.matvec(h)
		probs, sel := make([]float64, ikE), make([]float64, ikE)
		order := make([]int, ikE)
		for e := range probs {
			probs[e] = 1 / (1 + math.Exp(-logits[e]))
			sel[e] = probs[e] + L.probsB[e]
			order[e] = e
		}
		sort.SliceStable(order, func(a, b int) bool { return sel[order[a]] > sel[order[b]] })
		var tot float64
		for k := 0; k < ikTopK; k++ {
			tot += probs[order[k]]
		}
		y := make([]float64, ikH)
		for k := 0; k < ikTopK; k++ {
			e := order[k]
			gu := L.gu[e].matvec(h)
			act := make([]float64, ikFF)
			for f := range act {
				g, u := gu[f], gu[ikFF+f]
				act[f] = ikBeta * math.Tanh(g/ikBeta) / (1 + math.Exp(-g)) * ikLinBeta * math.Tanh(u/ikLinBeta)
			}
			ye := L.dn[e].matvec(act)
			w := probs[e] / (tot + 1e-20) * ikEScale
			for c := range y {
				y[c] += w * ye[c]
			}
		}
		moe[i] = y
	}
	f := ikConvolve(moe, L.ffnPostConv, nil)
	out := make([][]float64, n)
	for i := range cur {
		out[i] = make([]float64, ikH)
		for c := range out[i] {
			out[i][c] = cur[i][c] + f[i][c]
		}
	}
	return out
}

// forward is the graph of inkling2-loop.cpp; it returns the softcapped logits of the unpadded vocabulary at the
// last position.
func (m *ikModel) forward(toks []int) []float64 {
	cur := make([][]float64, len(toks))
	for i, tk := range toks {
		cur[i] = ikNorm(m.embd[tk*ikH:(tk+1)*ikH], m.tokNorm)
	}
	var blocks [][][]float64
	visited := 0
	done := func() bool { return m.visitLimit > 0 && visited >= m.visitLimit }
	visit := func(il, ip int, cur [][]float64, blocks *[][][]float64, msgs [][][]float64) [][]float64 {
		out := m.layer(il, ip, cur, blocks, msgs)
		visited++
		return out
	}
	for il := 0; il < ikStart && !done(); il++ {
		cur = visit(il, il, cur, &blocks, nil)
	}
	prelude := cur
	preludeBlocks := append([][][]float64(nil), blocks...)
	for pass := 0; pass < ikPasses && !done(); pass++ {
		var bank [][][]float64
		var bankOut [][]float64
		if pass > 0 {
			bank = append(bank, blocks[len(preludeBlocks)+1:]...)
			bankOut = cur
			cur = prelude
			blocks = append([][][]float64(nil), preludeBlocks...)
		}
		for ip := ikStart; ip < ikEnd && !done(); ip++ {
			var msgs [][][]float64
			if pass > 0 {
				msgs = ikMix(bank, bankOut, m.layers[ip].msgQ, 4)
			}
			cur = visit(ip, ip, cur, &blocks, msgs)
		}
	}
	for il := ikEnd; il < ikLayers && !done(); il++ {
		cur = visit(il, il, cur, &blocks, nil)
	}
	last := ikMix(blocks, cur, m.outResQ, 1)[0]
	m.lastHidden = ikMap(last, func(r []float64) []float64 { return ikNorm(r, m.outNorm) })
	h := m.lastHidden[len(last)-1]
	lg := m.out.matvec(h)[:ikVocab]
	for i := range lg {
		lg[i] = ikSoftcap * math.Tanh(lg[i]/ikSoftcap)
	}
	return lg
}

func (m *ikModel) greedy(prompt []int, n int) []int {
	toks := append([]int(nil), prompt...)
	var out []int
	for len(out) < n {
		lg := m.forward(toks)
		best := 0
		for i, v := range lg {
			if v > lg[best] {
				best = i
			}
		}
		toks = append(toks, best)
		out = append(out, best)
	}
	return out
}

func ikPrompts() [][]int {
	rng := rand.New(rand.NewSource(17))
	var out [][]int
	for _, n := range []int{3, 10, 21} {
		p := make([]int, n)
		for i := range p {
			p[i] = rng.Intn(ikVocab)
		}
		out = append(out, p)
	}
	return out
}

// TestInklingTinyMatchesReference: the engine's greedy continuation equals the float64 reference, one sequence per
// call (prefill tiles, then one-token decode steps carrying the convolution histories and the rings).
func TestInklingTinyMatchesReference(t *testing.T) {
	path, model := writeTinyInklingGGUF(t, 3)
	prompts := ikPrompts()
	const newTokens = 10
	wantKV := map[string][]string{}
	for _, kv := range []string{"fp32", "q8_0"} {
		model.kvQ8 = kv == "q8_0"
		for _, p := range prompts {
			wantKV[kv] = append(wantKV[kv], tfDecode(model.greedy(p, newTokens)))
		}
	}
	model.kvQ8 = false
	for _, plat := range tfSupportedPlatforms(t) {
		for _, kv := range []string{"fp32", "q8_0"} {
			want := wantKV[kv]
			for _, tile := range []int{0, 1, 4} { // 0: the tile GenerateBatched chooses
				t.Run(fmt.Sprintf("%s/kv_%s/tile_%d", plat, kv, tile), func(t *testing.T) {
					setForTest(t, &prefillTileForce, tile)
					mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: kv, KVBudgetBytes: 64 << 20})
					require.NotNil(t, mr.experts, "the routed experts load into the expert store")
					got := tfRun(t, mr, prompts, newTokens)
					t.Logf("want %q got %q", want, got)
					// The fp32-cache rows at the default tile are held to exact tokens while carrying the same
					// ~4e-3 as the relaxed case below: they pass on margin that happens to be there, not on
					// margin the fp16 tiles guarantee. Read the comment below before suspecting the cache.
					if kv == "fp32" || tile == 1 {
						require.Equal(t, want, got)
						return
					}
					// Not the cache: the default tile is wider than 16 rows, and past that compileGEMV's
					// gemvBatchMaxM sends every GEMM of the tile to the matrix-unit kernel, whose weight AND
					// activation tiles are fp16 (quantization.metal's MG_GEMM_T). Measured against the float64
					// reference position by position, the head input after the FIRST visit then stands ~4e-3
					// from it where a 16-row tile reaches ~3e-6 -- and it does so for an fp32 cache exactly as
					// much as for a quantized one. The toy amplifies whatever it is given
					// (TestInklingTinyOracleErrorByVisit), so tokens part company within a few steps; a
					// quantized cache merely starts ~5x further out and is therefore the one that flips first,
					// which is why this is the subtest that relaxes rather than the fp32 one above. The first
					// token of each prompt has to agree, and the exact comparison is the one-row tile above.
					for i := range want {
						require.Equal(t, want[i][:1], got[i][:1], "prompt %d", i)
					}
				})
			}
		}
	}
}

// TestInklingTinyBatchedRows: sequences of different lengths in one batch (padding rows never touch a history or
// the KV, finished rows are compacted away) answer exactly as each does alone.
func TestInklingTinyBatchedRows(t *testing.T) {
	path, model := writeTinyInklingGGUF(t, 3)
	prompts := ikPrompts()
	want := make([]string, len(prompts))
	rowMax := []int{10, 4, 7} // rows finishing at different steps exercise the compaction of the histories
	for i, p := range prompts {
		want[i] = tfDecode(model.greedy(p, rowMax[i]))
	}
	for _, plat := range tfSupportedPlatforms(t) {
		t.Run(fmt.Sprint(plat), func(t *testing.T) {
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 64 << 20})
			batch := make([][]int32, len(prompts))
			for i, p := range prompts {
				for _, v := range p {
					batch[i] = append(batch[i], int32(v))
				}
			}
			got, err := mr.GenerateBatched(context.Background(), batch, text.SamplingConfig{Temperature: 0, TopP: 1}, 10, nil, nil, &BatchedExtras{RowMaxTokens: rowMax})
			require.NoError(t, err)
			require.Equal(t, want, got)
		})
	}
}

// TestInklingTinyLoopPasses: the greedy continuation matches the float64 reference at three loop-core passes as
// well as at two. Two passes only ever exercise a later pass that reads the prelude's own bank; three is the first
// count where a later pass reads a message bank another later pass wrote, which is what the real checkpoints run.
func TestInklingTinyLoopPasses(t *testing.T) {
	for _, passes := range []int{2, 3} {
		for _, plat := range tfSupportedPlatforms(t) {
			t.Run(fmt.Sprintf("passes%d/%v", passes, plat), func(t *testing.T) {
				old := ikPasses
				ikPasses = passes
				defer func() { ikPasses = old }()
				path, model := writeTinyInklingGGUF(t, 3)
				prompt := make([]int, 12)
				for i := range prompt {
					prompt[i] = (i*7 + 3) % ikVocab
				}
				model.kvQ8 = false
				want := tfDecode(model.greedy(prompt, 8))
				mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 256 << 20})
				require.Equal(t, []string{want}, tfRun(t, mr, [][]int{prompt}, 8))
			})
		}
	}
}

// TestInklingTinySpeculative: a speculative round over the looped stack answers exactly like plain decoding. The
// convolution histories are advanced for every position the round feeds, accepted or not, so a rejected guess has to
// put them back (batched.go's recurrent snapshot) -- the prompts repeat so the draft actually drafts and rounds get
// rejected.
func TestInklingTinySpeculative(t *testing.T) {
	path, model := writeTinyInklingGGUF(t, 3)
	var prompts [][]int
	for _, base := range ikPrompts() {
		p := append([]int(nil), base...)
		for r := 0; r < 4; r++ {
			p = append(p, base...)
		}
		prompts = append(prompts, p)
	}
	const newTokens = 16
	model.kvQ8 = false
	want := make([]string, len(prompts))
	for i, p := range prompts {
		want[i] = tfDecode(model.greedy(p, newTokens))
	}
	for _, plat := range tfSupportedPlatforms(t) {
		t.Run(fmt.Sprint(plat), func(t *testing.T) {
			setForTest(t, &prefillTileForce, 1)
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 256 << 20})
			mr.AttachBrain(newStubBrain(t))
			mr.SpeculativeBrain, mr.DraftTokens = true, 8
			got := tfRun(t, mr, prompts, newTokens)
			for i := range want {
				require.Equal(t, want[i], got[i], "prompt %d", i)
			}
		})
	}
}

// TestInklingTinyPrefixCache: rows resume from their own checkpoints. The convolution histories cannot be cut back
// to an arbitrary position -- they are the running result of every token so far -- so a cached row resumes from a
// checkpoint taken at one exact length (batched.go's recurrent region IO), and the answer must be the cold one.
func TestInklingTinyPrefixCache(t *testing.T) {
	path, model := writeTinyInklingGGUF(t, 3)
	model.kvQ8 = false
	const newTokens = 10
	for _, plat := range tfSupportedPlatforms(t) {
		t.Run(fmt.Sprint(plat), func(t *testing.T) {
			setForTest(t, &prefillTileForce, 1)
			cached := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 256 << 20, KVCacheSeqs: 4})
			cold := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 256 << 20})
			run := func(prompts [][]int) BatchedStats {
				var st BatchedStats
				ids := make([][]int32, len(prompts))
				for i, p := range prompts {
					ids[i] = make([]int32, len(p))
					for j, v := range p {
						ids[i][j] = int32(v)
					}
				}
				cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
				got, err := cached.GenerateBatched(context.Background(), ids, cfg, newTokens, nil, &st, nil)
				require.NoError(t, err)
				want, err := cold.GenerateBatched(context.Background(), ids, cfg, newTokens, nil, nil, nil)
				require.NoError(t, err)
				require.Equal(t, want, got, "the cache must not change the answer")
				return st
			}
			seq := func(seed, n int) []int {
				out := make([]int, n)
				for i := range out {
					out[i] = (seed*13 + i*7) % ikVocab
				}
				return out
			}
			a, b := seq(1, 24), seq(2, 20)
			run([][]int{a})
			run([][]int{b})
			st := run([][]int{append(append([]int(nil), a...), seq(5, 6)...)})
			require.Positive(t, st.CachedTokens, "the second call resumes from the first call's checkpoint")
			run([][]int{append(append([]int(nil), b...), seq(6, 6)...), append(append([]int(nil), a...), seq(7, 6)...)})
		})
	}
}

// TestInklingTinyContinuous: more requests than slots. A row that finishes is swapped out and the next request
// takes its slot, which for a looped model means its convolution histories are zeroed before it starts -- every
// answer must be the one the request gets on its own.
func TestInklingTinyContinuous(t *testing.T) {
	path, model := writeTinyInklingGGUF(t, 3)
	model.kvQ8 = false
	const newTokens = 8
	seq := func(seed, n int) []int32 {
		out := make([]int32, n)
		for i := range out {
			out[i] = int32((seed*11 + i*5) % ikVocab)
		}
		return out
	}
	prompts := [][]int32{seq(1, 18), seq(2, 12), seq(3, 15), seq(4, 9), seq(5, 21)}
	for _, plat := range tfSupportedPlatforms(t) {
		t.Run(fmt.Sprint(plat), func(t *testing.T) {
			setForTest(t, &prefillTileForce, 1)
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 256 << 20})
			cfg := text.SamplingConfig{Temperature: 0, TopP: 1}
			alone := make([]string, len(prompts))
			for i, p := range prompts {
				got, err := mr.GenerateBatched(context.Background(), [][]int32{p}, cfg, newTokens, nil, nil, nil)
				require.NoError(t, err)
				alone[i] = got[0]
			}
			var st BatchedStats
			got, err := mr.GenerateBatched(context.Background(), prompts, cfg, newTokens, nil, &st,
				&BatchedExtras{ImageTokenID: -1, Slots: 2})
			require.NoError(t, err)
			require.Equal(t, alone, got, "a refilled slot must answer as the request does alone")
			require.Positive(t, st.Refills, "more requests than slots means refills")
		})
	}
}

// TestInklingTinyPreTokenizer: the GGUF's tokenizer.ggml.pre selects the GPT-4o split, no BOS is prepended.
func TestInklingTinyPreTokenizer(t *testing.T) {
	path, _ := writeTinyInklingGGUF(t, 3)
	mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 64 << 20})
	ids, err := mr.Tokenizer.Encode("ab", true, true)
	require.NoError(t, err)
	require.Equal(t, []int32{0, 1}, ids)
}
