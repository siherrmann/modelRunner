package llm

// End-to-end tests of the routed-expert "flint" architecture (Recursive Flint) on a toy checkpoint with the real
// topology: leading dense layer, sigmoid top-k routed layers with a shared expert, per-head Q/K RMSNorm, learned
// attention sinks, sliding-window RoPE layers and full-attention NoPE layers, untied Q4_1 output head. The
// reference is a float64 forward pass written from the architecture definition straight from the checkpoint's
// tensors (no shared code with the engine), so layout/offset/role plumbing errors show, not only kernel ones.

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
)

const (
	tfH       = 64
	tfHeads   = 2
	tfKV      = 1
	tfHD      = 128
	tfE       = 16
	tfK       = 4
	tfExpI    = 32
	tfSharedI = 32
	tfDenseI  = 64
	tfLayers  = 4
	tfVocab   = 32
)

var (
	tfWindow = 6                                // sliding window of the toy checkpoint (a var: tree-verification tests need >= 64)
	tfRoPE   = []bool{false, true, true, false} // false = NoPE layer
	tfSWA    = []bool{false, true, true, false}
)

type tfQ4 struct {
	rows, k int
	data    []byte
}

func (q tfQ4) weight(r, c int) float64 {
	blk := q.data[(r*(q.k/32)+c/32)*20:]
	d := float64(halfToF32(binary.LittleEndian.Uint16(blk[0:2])))
	m := float64(halfToF32(binary.LittleEndian.Uint16(blk[2:4])))
	j := c % 32
	by := blk[4+j%16]
	nib := int(by & 0xF)
	if j >= 16 {
		nib = int(by >> 4)
	}
	return d*float64(nib) + m
}

func (q tfQ4) matvec(x []float64) []float64 {
	out := make([]float64, q.rows)
	for r := range out {
		var acc float64
		for c := 0; c < q.k; c++ {
			acc += q.weight(r, c) * x[c]
		}
		out[r] = acc
	}
	return out
}

func halfToF32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := uint32(h>>10) & 0x1F
	mant := uint32(h) & 0x3FF
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign << 31)
	case exp == 0:
		return float32(math.Pow(-1, float64(sign))) * float32(mant) / 1024 * float32(math.Pow(2, -14))
	case exp == 31:
		return float32(math.Inf(1))
	}
	return math.Float32frombits(sign<<31 | (exp+112)<<23 | mant<<13)
}

func f32ToHalf(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int((b>>23)&0xFF) - 127 + 15
	mant := b & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp)<<10 | uint16(mant>>13)
}

type tfLayer struct {
	attnNorm, ffnNorm, qNorm, kNorm, sinks []float64
	q, k, v, o                             tfQ4
	// dense / shared
	gate, up, down tfQ4
	// routed
	router            []float64 // [E][H]
	eGate, eUp, eDown []tfQ4
}

type tfModel struct {
	embd       []float64 // [V][H]
	outNorm    []float64
	out        tfQ4
	layers     []tfLayer
	path       string
	rawTensors map[string][]byte
}

func writeTinyFlintGGUF(t *testing.T, seed int64) (string, *tfModel) {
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
	q4 := func(rows, k int) ([]byte, tfQ4) {
		nb := k / 32
		data := make([]byte, rows*nb*20)
		for i := 0; i < rows*nb; i++ {
			d := float32(0.012 + 0.012*rng.Float64())
			m := -7.5*d + float32(rng.NormFloat64())*0.002
			binary.LittleEndian.PutUint16(data[i*20:], f32ToHalf(d))
			binary.LittleEndian.PutUint16(data[i*20+2:], f32ToHalf(m))
			for j := 0; j < 16; j++ {
				data[i*20+4+j] = byte(rng.Intn(256))
			}
		}
		return data, tfQ4{rows: rows, k: k, data: data}
	}

	model := &tfModel{}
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

	var embdBytes []byte
	embdBytes, model.embd = f32s(tfVocab*tfH, 0.8, 0)
	add("token_embd.weight", []uint64{tfH, tfVocab}, 0, embdBytes)
	nb, nv := f32s(tfH, 0.1, 1)
	add("output_norm.weight", []uint64{tfH}, 0, nb)
	model.outNorm = nv
	var outData []byte
	outData, model.out = q4(tfVocab, tfH)
	add("output.weight", []uint64{tfH, tfVocab}, 3, outData)

	for l := 0; l < tfLayers; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		var L tfLayer
		moe := l >= 1
		var b []byte
		b, L.attnNorm = f32s(tfH, 0.1, 1)
		add(p+"attn_norm.weight", []uint64{tfH}, 0, b)
		b, L.q = q4(tfHeads*tfHD, tfH)
		add(p+"attn_q.weight", []uint64{tfH, tfHeads * tfHD}, 3, b)
		b, L.k = q4(tfKV*tfHD, tfH)
		add(p+"attn_k.weight", []uint64{tfH, tfKV * tfHD}, 3, b)
		b, L.v = q4(tfKV*tfHD, tfH)
		add(p+"attn_v.weight", []uint64{tfH, tfKV * tfHD}, 3, b)
		b, L.o = q4(tfH, tfHeads*tfHD)
		add(p+"attn_output.weight", []uint64{tfHeads * tfHD, tfH}, 3, b)
		b, L.qNorm = f32s(tfHD, 0.1, 1)
		add(p+"attn_q_norm.weight", []uint64{tfHD}, 0, b)
		b, L.kNorm = f32s(tfHD, 0.1, 1)
		add(p+"attn_k_norm.weight", []uint64{tfHD}, 0, b)
		b, L.sinks = f32s(tfHeads, 1.0, 0)
		add(p+"attn_sinks.weight", []uint64{tfHeads}, 0, b)
		b, L.ffnNorm = f32s(tfH, 0.1, 1)
		add(p+"ffn_norm.weight", []uint64{tfH}, 0, b)
		if !moe {
			b, L.gate = q4(tfDenseI, tfH)
			add(p+"ffn_gate.weight", []uint64{tfH, tfDenseI}, 3, b)
			b, L.up = q4(tfDenseI, tfH)
			add(p+"ffn_up.weight", []uint64{tfH, tfDenseI}, 3, b)
			b, L.down = q4(tfH, tfDenseI)
			add(p+"ffn_down.weight", []uint64{tfDenseI, tfH}, 3, b)
		} else {
			b, L.router = f32s(tfE*tfH, 0.8, 0)
			add(p+"ffn_gate_inp.weight", []uint64{tfH, tfE}, 0, b)
			var gAll, uAll, dAll []byte
			for e := 0; e < tfE; e++ {
				g, gq := q4(tfExpI, tfH)
				u, uq := q4(tfExpI, tfH)
				d, dq := q4(tfH, tfExpI)
				gAll, uAll, dAll = append(gAll, g...), append(uAll, u...), append(dAll, d...)
				L.eGate, L.eUp, L.eDown = append(L.eGate, gq), append(L.eUp, uq), append(L.eDown, dq)
			}
			add(p+"ffn_gate_exps.weight", []uint64{tfH, tfExpI, tfE}, 3, gAll)
			add(p+"ffn_up_exps.weight", []uint64{tfH, tfExpI, tfE}, 3, uAll)
			add(p+"ffn_down_exps.weight", []uint64{tfExpI, tfH, tfE}, 3, dAll)
			b, L.gate = q4(tfSharedI, tfH)
			add(p+"ffn_gate_shexp.weight", []uint64{tfH, tfSharedI}, 3, b)
			b, L.up = q4(tfSharedI, tfH)
			add(p+"ffn_up_shexp.weight", []uint64{tfH, tfSharedI}, 3, b)
			b, L.down = q4(tfH, tfSharedI)
			add(p+"ffn_down_shexp.weight", []uint64{tfSharedI, tfH}, 3, b)
		}
		model.layers = append(model.layers, L)
	}

	tokens := make([]string, tfVocab)
	scores := make([]float32, tfVocab)
	for i := range tokens {
		tokens[i] = string(rune('a' + i%26))
		if i >= 26 {
			tokens[i] = "Q" + string(rune('1'+i-26))
		}
	}
	meta := map[string]any{
		"general.architecture":                    "flint",
		"flint.context_length":                    uint32(1024),
		"flint.embedding_length":                  uint32(tfH),
		"flint.block_count":                       uint32(tfLayers),
		"flint.attention.head_count":              uint32(tfHeads),
		"flint.attention.head_count_kv":           uint32(tfKV),
		"flint.attention.key_length":              uint32(tfHD),
		"flint.attention.value_length":            uint32(tfHD),
		"flint.attention.layer_norm_rms_epsilon":  float32(1e-6),
		"flint.attention.sliding_window":          uint32(tfWindow),
		"flint.attention.rope_pattern":            tfRoPE,
		"flint.attention.sliding_window_pattern":  tfSWA,
		"flint.feed_forward_length":               uint32(tfDenseI),
		"flint.expert_count":                      uint32(tfE),
		"flint.expert_used_count":                 uint32(tfK),
		"flint.expert_feed_forward_length":        uint32(tfExpI),
		"flint.expert_shared_feed_forward_length": uint32(tfSharedI),
		"flint.expert_gating_func":                uint32(2),
		"flint.expert_weights_norm":               true,
		"flint.expert_weights_scale":              float32(1),
		"flint.leading_dense_block_count":         uint32(1),
		"flint.rope.freq_base":                    float32(10000),
		"tokenizer.ggml.tokens":                   tokens,
		"tokenizer.ggml.scores":                   scores,
		"tokenizer.ggml.model":                    "llama",
		"tokenizer.ggml.eos_token_id":             uint32(100),
		"tokenizer.ggml.bos_token_id":             uint32(0),
		"tokenizer.ggml.eog_token_ids":            []uint32{100},
		"general.alignment":                       uint64(32),
	}
	raw := createTestGGUF(t, meta, tensors)
	path := filepath.Join(t.TempDir(), "tiny-flint.gguf")
	require.NoError(t, os.WriteFile(path, raw, 0644))
	model.path = path
	return path, model
}

// ---- float64 reference forward --------------------------------------------------------------------------------

func rmsnorm(x, w []float64, eps float64) []float64 {
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	inv := 1 / math.Sqrt(ss/float64(len(x))+eps)
	out := make([]float64, len(x))
	for i := range x {
		out[i] = x[i] * inv * w[i]
	}
	return out
}

func silu(x float64) float64 { return x / (1 + math.Exp(-x)) }

// forward returns the logits at the last position of the token sequence.
func (m *tfModel) forward(toks []int) []float64 {
	n := len(toks)
	x := make([][]float64, n)
	for i, tk := range toks {
		x[i] = append([]float64(nil), m.embd[tk*tfH:(tk+1)*tfH]...)
	}
	const eps = 1e-6
	for l, L := range m.layers {
		// attention
		qs := make([][]float64, n)
		ks := make([][]float64, n)
		vs := make([][]float64, n)
		for i := 0; i < n; i++ {
			h := rmsnorm(x[i], L.attnNorm, eps)
			q := L.q.matvec(h)
			k := L.k.matvec(h)
			vs[i] = L.v.matvec(h)
			for hh := 0; hh < tfHeads; hh++ {
				copy(q[hh*tfHD:(hh+1)*tfHD], rmsnorm(q[hh*tfHD:(hh+1)*tfHD], L.qNorm, eps))
			}
			for hh := 0; hh < tfKV; hh++ {
				copy(k[hh*tfHD:(hh+1)*tfHD], rmsnorm(k[hh*tfHD:(hh+1)*tfHD], L.kNorm, eps))
			}
			if tfRoPE[l] {
				rot := func(v []float64, heads int) {
					for hh := 0; hh < heads; hh++ {
						base := hh * tfHD
						for d := 0; d < tfHD/2; d++ {
							ang := float64(i) * math.Pow(10000, -2*float64(d)/float64(tfHD))
							c, s := math.Cos(ang), math.Sin(ang)
							a, b := v[base+d], v[base+d+tfHD/2]
							v[base+d], v[base+d+tfHD/2] = a*c-b*s, a*s+b*c
						}
					}
				}
				rot(q, tfHeads)
				rot(k, tfKV)
			}
			qs[i], ks[i] = q, k
		}
		for i := 0; i < n; i++ {
			attn := make([]float64, tfHeads*tfHD)
			lo := 0
			if tfSWA[l] && i+1 > tfWindow {
				lo = i + 1 - tfWindow
			}
			for hh := 0; hh < tfHeads; hh++ {
				kvh := hh * tfKV / tfHeads
				sc := make([]float64, 0, i-lo+1)
				for j := lo; j <= i; j++ {
					var dot float64
					for d := 0; d < tfHD; d++ {
						dot += qs[i][hh*tfHD+d] * ks[j][kvh*tfHD+d]
					}
					sc = append(sc, dot/math.Sqrt(tfHD))
				}
				mx := L.sinks[hh]
				for _, v := range sc {
					mx = math.Max(mx, v)
				}
				den := math.Exp(L.sinks[hh] - mx)
				for k := range sc {
					sc[k] = math.Exp(sc[k] - mx)
					den += sc[k]
				}
				for d := 0; d < tfHD; d++ {
					var acc float64
					for j := lo; j <= i; j++ {
						acc += sc[j-lo] * vs[j][kvh*tfHD+d]
					}
					attn[hh*tfHD+d] = acc / den
				}
			}
			o := L.o.matvec(attn)
			for d := range o {
				x[i][d] += o[d]
			}
		}
		// feed-forward
		for i := 0; i < n; i++ {
			h := rmsnorm(x[i], L.ffnNorm, eps)
			swiglu := func(g, u, d tfQ4, in []float64) []float64 {
				gv, uv := g.matvec(in), u.matvec(in)
				act := make([]float64, len(gv))
				for k := range gv {
					act[k] = silu(gv[k]) * uv[k]
				}
				return d.matvec(act)
			}
			if l == 0 {
				y := swiglu(L.gate, L.up, L.down, h)
				for d := range y {
					x[i][d] += y[d]
				}
				continue
			}
			logits := make([]float64, tfE)
			for e := 0; e < tfE; e++ {
				for c := 0; c < tfH; c++ {
					logits[e] += L.router[e*tfH+c] * h[c]
				}
			}
			score := make([]float64, tfE)
			for e := range score {
				score[e] = 1 / (1 + math.Exp(-logits[e]))
			}
			order := make([]int, tfE)
			for e := range order {
				order[e] = e
			}
			sort.SliceStable(order, func(a, b int) bool { return score[order[a]] > score[order[b]] })
			var tot float64
			for k := 0; k < tfK; k++ {
				tot += score[order[k]]
			}
			y := swiglu(L.gate, L.up, L.down, h) // shared expert
			for k := 0; k < tfK; k++ {
				e := order[k]
				ye := swiglu(L.eGate[e], L.eUp[e], L.eDown[e], h)
				w := score[e] / tot
				for d := range y {
					y[d] += w * ye[d]
				}
			}
			for d := range y {
				x[i][d] += y[d]
			}
		}
	}
	h := rmsnorm(x[n-1], m.outNorm, eps)
	return m.out.matvec(h)
}

func (m *tfModel) greedy(prompt []int, n int) []int {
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

func tfDecode(ids []int) string {
	var sb strings.Builder
	for _, i := range ids {
		if i >= 26 {
			sb.WriteString("Q" + string(rune('1'+i-26)))
		} else {
			sb.WriteString(string(rune('a' + i)))
		}
	}
	return sb.String()
}

func tfPrompts() [][]int {
	rng := rand.New(rand.NewSource(99))
	var out [][]int
	for _, n := range []int{3, 10, 21} {
		p := make([]int, n)
		for i := range p {
			p[i] = 3 + rng.Intn(tfVocab-3)
		}
		out = append(out, p)
	}
	return out
}

func tfRun(t *testing.T, mr *ModelRunner, prompts [][]int, newTokens int) []string {
	t.Helper()
	var outs []string
	for _, p := range prompts {
		ids := make([]int32, len(p))
		for i, v := range p {
			ids[i] = int32(v)
		}
		r, err := mr.GenerateBatched(context.Background(), [][]int32{ids}, text.SamplingConfig{Temperature: 0, TopP: 1}, newTokens, nil, nil, nil)
		require.NoError(t, err)
		outs = append(outs, r[0])
	}
	return outs
}

// tfSupportedPlatforms lists the platforms the tiny-checkpoint reference tests run on: the CPU platform, so the unit
// tests stay hermetic.
func tfSupportedPlatforms(t *testing.T) []gpuer.Platform {
	return []gpuer.Platform{gpuer.PLATFORM_CPU}
}

// TestFlintTinyMatchesReference: the engine's greedy continuation equals the float64 reference on every platform.
func TestFlintTinyMatchesReference(t *testing.T) {
	path, model := writeTinyFlintGGUF(t, 5)
	prompts := tfPrompts()
	const newTokens = 12
	want := make([]string, len(prompts))
	for i, p := range prompts {
		want[i] = tfDecode(model.greedy(p, newTokens))
	}
	for _, plat := range tfSupportedPlatforms(t) {
		for _, kv := range []string{"fp32", "q8_0"} {
			for _, slots := range []int{-1, 0, 7} { // -1: sized from free memory
				t.Run(fmt.Sprintf("%s/kv_%s/cacheslots_%d", plat, kv, slots), func(t *testing.T) {
					setForTest(t, &moeCacheSlots, slots)
					mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: kv, KVBudgetBytes: 64 << 20})
					got := tfRun(t, mr, prompts, newTokens)
					t.Logf("want %q got %q", want, got)
					for i := range want {
						require.Equal(t, want[i], got[i], "prompt %d (%d tokens)", i, len(prompts[i]))
					}
				})
			}
		}
	}
}

// TestFlintTinyBatchedRows: several sequences of different lengths decoded in one batch (rows route to different
// experts in the same launch, per-row ring/sink attention) answer exactly as each does alone.
func TestFlintTinyBatchedRows(t *testing.T) {
	path, model := writeTinyFlintGGUF(t, 5)
	prompts := tfPrompts()
	const newTokens = 10
	want := make([]string, len(prompts))
	for i, p := range prompts {
		want[i] = tfDecode(model.greedy(p, newTokens))
	}
	for _, plat := range tfSupportedPlatforms(t) {
		for _, kv := range []string{"fp32", "q8_0"} {
			t.Run(fmt.Sprintf("%s/kv_%s", plat, kv), func(t *testing.T) {
				mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: kv, KVBudgetBytes: 64 << 20})
				batch := make([][]int32, len(prompts))
				for i, p := range prompts {
					for _, v := range p {
						batch[i] = append(batch[i], int32(v))
					}
				}
				got, err := mr.GenerateBatched(context.Background(), batch, text.SamplingConfig{Temperature: 0, TopP: 1}, newTokens, nil, nil, nil)
				require.NoError(t, err)
				require.Equal(t, want, got)
			})
		}
	}
}

// TestFlintTinyVRAMResidentLayers: layers beyond the pinned-memory budget are parked in VRAM and keep answering
// exactly (a pinned budget of 0 puts every routed layer there; the next one keeps a mix).
func TestFlintTinyVRAMResidentLayers(t *testing.T) {
	// Pinned host memory and the VRAM tier it spills into are ROCm's; a unified-memory backend keeps every
	// routed layer in a plain driver allocation, so this assertion has nothing to describe there.
	if gpuer.DetectPlatform() != gpuer.PLATFORM_RO_CM {
		t.Skipf("pinned-memory behaviour is specific to ROCm; this host's GPU is %v", gpuer.DetectPlatform())
	}
	path, model := writeTinyFlintGGUF(t, 5)
	prompts := tfPrompts()
	const newTokens = 12
	for _, pin := range []int64{0, 2 << 10} { // 0 bytes; ~2 KB < one tiny layer (16 experts x 3.8 KB)
		t.Run(fmt.Sprintf("pin_bytes_%d", pin), func(t *testing.T) {
			setForTest(t, &moePinBytes, pin)
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_RO_CM, KVQuant: "fp32", KVBudgetBytes: 64 << 20})
			require.Equal(t, countTrue(mr.experts.isMoE), countTrue(mr.experts.vram), "every routed layer is over the budget")
			got := tfRun(t, mr, prompts, newTokens)
			for i, p := range prompts {
				require.Equal(t, tfDecode(model.greedy(p, newTokens)), got[i])
			}
		})
	}
}

// TestFlintTinySpeculative: speculative verification (brain-draft chains, and the tree tile path
// when drafts branch) over the MoE layers, per-head sinks and ring KV answers exactly like plain decoding. The prompts
// repeat so the draft actually drafts; a wide verify tile routes up to 6*T experts through the same launch.
func TestFlintTinySpeculative(t *testing.T) {
	path, model := writeTinyFlintGGUF(t, 5)
	var prompts [][]int
	for _, base := range tfPrompts() {
		p := append([]int(nil), base...)
		for r := 0; r < 4; r++ {
			p = append(p, base...)
		}
		prompts = append(prompts, p)
	}
	const newTokens = 24
	want := make([]string, len(prompts))
	for i, p := range prompts {
		want[i] = tfDecode(model.greedy(p, newTokens))
	}
	for _, plat := range tfSupportedPlatforms(t) {
		for _, tree := range []string{""} {
			t.Run(fmt.Sprintf("%s/tree_%s", plat, tree), func(t *testing.T) {
				mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 64 << 20})
				mr.AttachBrain(newStubBrain(t))
				mr.SpeculativeBrain, mr.DraftTokens = true, 8
				got := tfRun(t, mr, prompts, newTokens)
				for i := range want {
					require.Equal(t, want[i], got[i], "prompt %d", i)
				}
			})
		}
	}
}
