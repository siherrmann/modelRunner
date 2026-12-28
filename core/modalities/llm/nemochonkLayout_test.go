package llm

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// A toy NemoChonk checkpoint with the real topology and tensor formats, and a float64 forward pass that shares no code with the engine.
const (
	ncH, ncHeads, ncHD        = 64, 4, 64 // one KV head
	ncLayers, ncStreams       = 7, 3
	ncDelta, ncUpdates        = 2, 3
	ncKey, ncValue, ncTaps    = 128, 64, 4
	ncE, ncK, ncFF, ncLatent  = 24, 3, 64, 32
	ncDense                   = 96
	ncIdxHeads, ncIdxDim      = 8, 32
	ncTopTokens               = 12 // attention gets sparse behind it
	ncConv                    = ncDelta * (ncKey + ncUpdates*(ncKey+ncValue))
	ncVocab                   = 32
	ncExpertScale, ncIndexEPS = 3.16, 1e-6
)

// The layers by kind: attention or recurrence, and a dense, a routed or no feed-forward block.
var (
	ncAttention = []bool{false, true, false, false, true, false, false}
	ncFeed      = []string{"dense", "moe", "moe", "", "moe", "moe", "dense"}
)

// ncMat is a dense matrix.
type ncMat struct {
	rows, cols int
	v          []float64
}

func (m ncMat) mul(x []float64) []float64 {
	out := make([]float64, m.rows)
	for r := range out {
		row, acc := m.v[r*m.cols:][:len(x)], 0.0 // a local sum: this is most of the time of the reference
		for c, xv := range x {
			acc += row[c] * xv
		}
		out[r] = acc
	}
	return out
}

// ncModel is the toy with its values and its reference forward pass.
type ncModel struct {
	t    map[string]ncMat
	tied float64 // by how little an expert or a token was preferred to one that was not taken, since it was last set
}

type ncTensor = struct {
	Name string
	Dims []uint64
	Type uint32
	Data []byte
}

const fp32, q8, bf16, mxfp4 = 0, 8, 30, 39

// ncTensors draws tensors for a file and notes their values in m.
func ncTensors(m *ncModel, seed int64) (tensors *[]ncTensor, put func(name string, typ uint32, scale, offset float64, dims ...int)) {
	rng := rand.New(rand.NewSource(seed))
	tensors = &[]ncTensor{}
	return tensors, func(name string, typ uint32, scale, offset float64, dims ...int) {
		n := 1
		var ne []uint64
		for _, d := range dims {
			n *= d
			ne = append(ne, uint64(d))
		}
		for len(ne) < 4 { // like the real file
			ne = append(ne, 1)
		}
		v, data := make([]float64, n), []byte{}
		switch typ {
		case q8:
			for b := 0; b < n; b += 32 {
				d := f32ToHalf(float32(scale * (0.8 + 0.4*rng.Float64()) * 3.4 / 255))
				data = binary.LittleEndian.AppendUint16(data, d)
				for j := range 32 {
					q := rng.Intn(255) - 127
					data, v[b+j] = append(data, byte(int8(q))), float64(halfToF32(d))*float64(q)
				}
			}
		case mxfp4:
			codes := []float64{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
			for b := 0; b < n; b += 32 {
				e := int(math.Round(math.Log2(scale/6))) + rng.Intn(2)
				block := make([]byte, 17)
				block[0] = byte(e + 128)
				for j := range 32 {
					q := rng.Intn(16)
					block[1+j%16] |= byte(q << (j / 16 * 4))
					v[b+j] = codes[q] * math.Ldexp(1, e)
				}
				data = append(data, block...)
			}
		case bf16:
			for i := range v {
				bits := math.Float32bits(float32(rng.NormFloat64()*scale+offset)) &^ 0xffff
				v[i], data = float64(math.Float32frombits(bits)), binary.LittleEndian.AppendUint16(data, uint16(bits>>16))
			}
		default:
			for i := range v {
				f := float32(rng.NormFloat64()*scale + offset)
				v[i], data = float64(f), binary.LittleEndian.AppendUint32(data, math.Float32bits(f))
			}
		}
		m.t[name] = ncMat{rows: n / dims[0], cols: dims[0], v: v}
		*tensors = append(*tensors, ncTensor{name, ne, typ, data})
	}
}

// putAttention draws the matrices of an attention layer, putExperts those of routed experts.
func putAttention(put func(name string, typ uint32, scale, offset float64, dims ...int), p string) {
	put(p+"attn_q.weight", q8, 0.15, 0, ncH, ncHeads*ncHD)
	put(p+"attn_k.weight", q8, 0.15, 0, ncH, ncHD)
	put(p+"attn_v.weight", q8, 0.15, 0, ncH, ncHD)
	put(p+"attn_output.weight", q8, 0.1, 0, ncHeads*ncHD, ncH)
	put(p+"indexer.attn_k.weight", q8, 0.2, 0, ncH, ncIdxDim)
	put(p+"indexer.attn_q_b.weight", q8, 0.2, 0, ncH, ncIdxHeads*ncIdxDim)
	put(p+"indexer.proj.weight", bf16, 0.2, 0, ncH, ncIdxHeads)
	put(p+"indexer.k_norm.weight", fp32, 0.1, 1, ncIdxDim)
	put(p+"indexer.k_norm.bias", fp32, 0.1, 0, ncIdxDim)
	put(p+"indexer.q_norm.weight", fp32, 0.1, 1, ncH)
	put(p+"indexer.q_norm.bias", fp32, 0.1, 0, ncH)
}

func putExperts(put func(name string, typ uint32, scale, offset float64, dims ...int), p string) {
	put(p+"ffn_pre_exp_norm.weight", fp32, 0.1, 1, ncH)
	put(p+"ffn_gate_inp.weight", fp32, 0.3, 0, ncH, ncE)
	put(p+"exp_probs_b.bias", fp32, 0.2, 0, ncE)
	put(p+"ffn_latent_down.weight", q8, 0.2, 0, ncH, ncLatent)
	put(p+"ffn_latent_up.weight", q8, 0.1, 0, ncLatent, ncH)
	put(p+"ffn_routed_norm.weight", fp32, 0.1, 1, ncLatent)
	put(p+"ffn_up_exps.weight", mxfp4, 0.3, 0, ncLatent, ncFF, ncE)
	put(p+"ffn_down_exps.weight", mxfp4, 0.2, 0, ncFF, ncLatent, ncE)
	put(p+"ffn_up_shexp.weight", q8, 0.2, 0, ncH, ncFF)
	put(p+"ffn_down_shexp.weight", q8, 0.1, 0, ncFF, ncH)
}

// writeTinyNemoChonkGGUF writes the toy; meta overrides its metadata.
func writeTinyNemoChonkGGUF(t *testing.T, seed int64, meta map[string]any) (string, *ncModel) {
	t.Helper()
	m := &ncModel{t: map[string]ncMat{}}
	tensors, put := ncTensors(m, seed)
	put("token_embd.weight", q8, 0.8, 0, ncH, ncVocab)
	put("output.weight", q8, 0.4, 0, ncH, ncVocab)
	put("output_norm.weight", fp32, 0.1, 1, ncH)
	put("hc_head_read.weight", fp32, 0.3, 0.5, ncStreams)
	kv, dense, experts := make([]uint32, ncLayers), make([]uint32, ncLayers), make([]uint32, ncLayers)
	for l := range ncLayers {
		p := fmt.Sprintf("blk.%d.", l)
		hyper := func(part, norm string) {
			put(p+part+"_read.weight", fp32, 0.3, 0.5, ncStreams)
			put(p+part+"_mix.weight", bf16, 0.3, 0.3, ncStreams, ncStreams)
			put(p+part+"_write.weight", fp32, 0.3, 0.8, ncStreams)
			put(p+norm, fp32, 0.1, 1, ncH)
		}
		hyper("hc_attn", "attn_norm.weight")
		if ncAttention[l] {
			kv[l] = 1
			putAttention(put, p)
		} else {
			put(p+"attn_q.weight", q8, 0.15, 0, ncH, ncDelta*ncKey)
			put(p+"attn_k.weight", q8, 0.15, 0, ncH, ncUpdates*ncDelta*ncKey)
			put(p+"attn_v.weight", q8, 0.15, 0, ncH, ncUpdates*ncDelta*ncValue)
			put(p+"attn_gate.weight", q8, 0.15, 0, ncH, ncDelta*ncValue)
			put(p+"attn_output.weight", q8, 0.1, 0, ncDelta*ncValue, ncH)
			put(p+"ssm_conv1d.weight", fp32, 0.4, 0.2, ncTaps, ncConv)
			put(p+"ssm_alpha.weight", q8, 0.1, 0, ncH, ncDelta)
			put(p+"ssm_beta.weight", q8, 0.1, 0, ncH, ncUpdates*ncDelta)
			put(p+"ssm_a.weight", fp32, 0.05, -0.3, ncDelta)
			put(p+"ssm_dt.bias", fp32, 0.3, -1, ncDelta)
			put(p+"ssm_norm.weight", fp32, 0.1, 1, ncDelta*ncValue)
		}
		if ncFeed[l] != "" {
			hyper("hc_ffn", "ffn_norm.weight")
		}
		switch ncFeed[l] {
		case "dense":
			dense[l] = ncDense
			put(p+"ffn_up.weight", q8, 0.2, 0, ncH, ncDense)
			put(p+"ffn_down.weight", q8, 0.1, 0, ncDense, ncH)
		case "moe":
			experts[l] = ncFF
			put(p+"hc_moe_read.weight", fp32, 0.3, 0.5, ncStreams)
			putExperts(put, p)
		}
	}
	tokens, scores := make([]string, ncVocab), make([]float32, ncVocab)
	for i := range tokens {
		tokens[i] = tfDecode([]int{i})
	}
	all := map[string]any{
		"general.architecture": "nemochonk", "general.alignment": uint64(32),
		"tokenizer.ggml.tokens": tokens, "tokenizer.ggml.scores": scores, "tokenizer.ggml.model": "llama",
		"tokenizer.ggml.eos_token_id": uint32(100), "tokenizer.ggml.bos_token_id": uint32(0),
	}
	for k, v := range map[string]any{
		"context_length": uint32(4096), "embedding_length": uint32(ncH), "block_count": uint32(ncLayers), "vocab_size": uint32(ncVocab),
		"feed_forward_length": dense, "expert_feed_forward_length": experts, "attention.head_count": uint32(ncHeads), "attention.head_count_kv": kv,
		"attention.key_length": uint32(ncHD), "attention.value_length": uint32(ncHD), "attention.layer_norm_rms_epsilon": float32(1e-5), "attention.layer_norm_epsilon": float32(ncIndexEPS),
		"rope.freq_base": float32(10000), "expert_count": uint32(ncE), "expert_used_count": uint32(ncK), "expert_shared_count": uint32(1),
		"expert_weights_scale": float32(ncExpertScale), "expert_weights_norm": true, "expert_gating_func": uint32(2), "moe_latent_size": uint32(ncLatent),
		"attention.indexer.head_count": uint32(ncIdxHeads), "attention.indexer.key_length": uint32(ncIdxDim), "attention.indexer.top_k": uint32(ncTopTokens),
		"ssm.conv_kernel": uint32(ncTaps), "ssm.group_count": uint32(ncDelta), "ssm.state_size": uint32(ncKey), "ssm.time_step_rank": uint32(ncDelta), "ssm.inner_size": uint32(ncDelta * ncValue),
		"router_bias_space": "score", "hyper_connection.count": uint32(ncStreams),
	} {
		all["nemochonk."+k] = v
	}
	for k, v := range meta {
		all[k] = v
	}
	path := filepath.Join(t.TempDir(), "tiny-nemochonk.gguf")
	require.NoError(t, os.WriteFile(path, createTestGGUF(t, all, *tensors), 0644))
	return path, m
}

// ncRMS is x scaled to a mean square of one, times w.
func ncRMS(x, w []float64) []float64 {
	sum := 0.0
	for _, v := range x {
		sum += v * v
	}
	scale, out := 1/math.Sqrt(sum/float64(len(x))+1e-5), make([]float64, len(x))
	for i, v := range x {
		out[i] = v * scale * w[i]
	}
	return out
}

func ncLayerNorm(x, w, b []float64) []float64 {
	mean, variance, out := 0.0, 0.0, make([]float64, len(x))
	for _, v := range x {
		mean += v / float64(len(x))
	}
	for _, v := range x {
		variance += (v - mean) * (v - mean) / float64(len(x))
	}
	for i, v := range x {
		out[i] = (v-mean)/math.Sqrt(variance+ncIndexEPS)*w[i] + b[i]
	}
	return out
}

func ncUnit(x []float64) []float64 {
	sum, out := 0.0, make([]float64, len(x))
	for _, v := range x {
		sum += v * v
	}
	for i, v := range x {
		out[i] = v / max(math.Sqrt(sum), 1e-6)
	}
	return out
}

func ncAct(x []float64) []float64 {
	for i, v := range x {
		v = max(0, 16*math.Tanh(v/16))
		x[i] = v * v
	}
	return x
}

func ncSigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func ncDot(a, b []float64) (sum float64) {
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// ncRows applies f to every row.
func ncRows(x [][]float64, f func(t int, row []float64) []float64) [][]float64 {
	out := make([][]float64, len(x))
	for t := range x {
		out[t] = f(t, x[t])
	}
	return out
}

func ncSoftmax(s []float64) []float64 {
	top, sum, out := math.Inf(-1), 0.0, make([]float64, len(s))
	for _, v := range s {
		top = max(top, v)
	}
	for i, v := range s {
		out[i] = math.Exp(v - top)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

// ncPrompts are prompts of several lengths; the longer ones leave the range of dense attention.
func ncPrompts() (prompts [][]int) {
	rng := rand.New(rand.NewSource(99))
	for _, n := range []int{3, 10, 17, 45} {
		p := make([]int, n)
		for i := range p {
			p[i] = 3 + rng.Intn(ncVocab-3)
		}
		prompts = append(prompts, p)
	}
	return prompts
}

// ncLead is how far the first choice of the reference has to lead for the engine, which rounds, to make the same one.
const ncLead = 1e-4

func ncSiLU(v float64) float64 { return v * ncSigmoid(v) }

// ncTop returns the k first of the order by falling score and how far the last of them leads.
func ncTop(score []float64, k int) (top []int, lead float64) {
	order := make([]int, len(score))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return score[order[a]] > score[order[b]] })
	if k >= len(order) {
		return order, math.Inf(1)
	}
	return order[:k], score[order[k-1]] - score[order[k]]
}

func (m *ncModel) attention(p string, x [][]float64) [][]float64 {
	q, k, v := m.linear(p+"attn_q.weight", x), m.linear(p+"attn_k.weight", x), m.linear(p+"attn_v.weight", x)
	key := ncRows(m.linear(p+"indexer.attn_k.weight", x), func(_ int, r []float64) []float64 {
		return ncLayerNorm(r, m.t[p+"indexer.k_norm.weight"].v, m.t[p+"indexer.k_norm.bias"].v)
	})
	out := ncRows(x, func(t int, row []float64) (out []float64) {
		iq := m.t[p+"indexer.attn_q_b.weight"].mul(ncLayerNorm(row, m.t[p+"indexer.q_norm.weight"].v, m.t[p+"indexer.q_norm.bias"].v))
		weight, score := m.t[p+"indexer.proj.weight"].mul(row), make([]float64, t+1)
		for s := range score {
			for h, w := range weight {
				score[s] += w * max(0, ncDot(iq[h*ncIdxDim:][:ncIdxDim], key[s]))
			}
		}
		seen, lead := ncTop(score, ncTopTokens)
		m.tied = min(m.tied, lead)
		for h := range ncHeads {
			att := make([]float64, len(seen))
			for i, s := range seen {
				att[i] = ncDot(q[t][h*ncHD:][:ncHD], k[s]) / math.Sqrt(ncHD)
			}
			sum := make([]float64, ncHD)
			for i, w := range ncSoftmax(att) {
				for d := range sum {
					sum[d] += w * v[seen[i]][d]
				}
			}
			out = append(out, sum...)
		}
		return out
	})
	return m.linear(p+"attn_output.weight", out)
}

func (m *ncModel) linear(name string, x [][]float64) [][]float64 {
	return ncRows(x, func(_ int, row []float64) []float64 { return m.t[name].mul(row) })
}

func (m *ncModel) recurrence(p string, x [][]float64) [][]float64 {
	mixed := ncRows(x, func(_ int, row []float64) (out []float64) {
		for _, part := range []string{"q", "k", "v"} {
			out = append(out, m.t[p+"attn_"+part+".weight"].mul(row)...)
		}
		return out
	})
	taps := m.t[p+"ssm_conv1d.weight"].v
	state := make([]float64, ncDelta*ncKey*ncValue)
	out := ncRows(x, func(t int, row []float64) (out []float64) {
		c := make([]float64, ncConv)
		for i := range c {
			for lag := 0; lag < ncTaps && lag <= t; lag++ {
				c[i] += taps[i*ncTaps+ncTaps-1-lag] * mixed[t-lag][i]
			}
			c[i] = ncSiLU(c[i])
		}
		alpha, beta, gate := m.t[p+"ssm_alpha.weight"].mul(row), m.t[p+"ssm_beta.weight"].mul(row), m.t[p+"attn_gate.weight"].mul(row)
		for h := range ncDelta {
			s := state[h*ncKey*ncValue:][:ncKey*ncValue]
			decay := math.Exp(math.Log1p(math.Exp(alpha[h]+m.t[p+"ssm_dt.bias"].v[h])) * m.t[p+"ssm_a.weight"].v[h])
			for i := range s {
				s[i] *= decay
			}
			read := func(key []float64) []float64 {
				got := make([]float64, ncValue)
				for i, kv := range key {
					for j := range got {
						got[j] += kv * s[i*ncValue+j]
					}
				}
				return got
			}
			for u := range ncUpdates {
				k := ncUnit(c[(1+u)*ncDelta*ncKey+h*ncKey:][:ncKey])
				v := c[(1+ncUpdates)*ncDelta*ncKey+u*ncDelta*ncValue+h*ncValue:][:ncValue]
				rate, old := ncSigmoid(beta[u*ncDelta+h]), read(k)
				for i, kv := range k {
					for j := range old {
						s[i*ncValue+j] += kv * rate * (v[j] - old[j])
					}
				}
			}
			got := read(ncUnit(c[h*ncKey:][:ncKey]))
			for j := range got {
				got[j] *= ncSiLU(gate[h*ncValue+j]) / math.Sqrt(ncKey)
			}
			out = append(out, ncRMS(got, m.t[p+"ssm_norm.weight"].v[h*ncValue:][:ncValue])...)
		}
		return out
	})
	return m.linear(p+"attn_output.weight", out)
}

func (m *ncModel) experts(p string, x, shortcut [][]float64) [][]float64 {
	up, down := m.t[p+"ffn_up_exps.weight"], m.t[p+"ffn_down_exps.weight"]
	return ncRows(x, func(t int, row []float64) []float64 {
		prob := m.t[p+"ffn_gate_inp.weight"].mul(shortcut[t])
		biased := make([]float64, ncE)
		for e := range prob {
			prob[e] = ncSigmoid(prob[e])
			biased[e] = prob[e] + m.t[p+"exp_probs_b.bias"].v[e]
		}
		top, lead := ncTop(biased, ncK)
		m.tied = min(m.tied, lead)
		total, latent, sum := 0.0, m.t[p+"ffn_latent_down.weight"].mul(shortcut[t]), make([]float64, ncLatent)
		for _, e := range top {
			total += prob[e]
		}
		for _, e := range top {
			act := ncAct(ncMat{rows: ncFF, cols: ncLatent, v: up.v[e*ncFF*ncLatent:]}.mul(latent))
			for d, y := range (ncMat{rows: ncLatent, cols: ncFF, v: down.v[e*ncFF*ncLatent:]}).mul(act) {
				sum[d] += float64(float32(ncExpertScale)) * prob[e] / total * y
			}
		}
		out := m.t[p+"ffn_latent_up.weight"].mul(ncRMS(sum, m.t[p+"ffn_routed_norm.weight"].v))
		for d, y := range m.t[p+"ffn_down_shexp.weight"].mul(ncAct(m.t[p+"ffn_up_shexp.weight"].mul(row))) {
			out[d] += y
		}
		return out
	})
}

// writeTinyDraftHead writes the draft head of a toy to a file of its own.
func writeTinyDraftHead(t *testing.T, seed int64, m *ncModel) string {
	t.Helper()
	tensors, put := ncTensors(m, seed)
	p := fmt.Sprintf("blk.%d.", ncLayers)
	put(p+"attn_norm.weight", fp32, 0.1, 1, ncH)
	put(p+"ffn_norm.weight", fp32, 0.1, 1, ncH)
	putAttention(put, p)
	putExperts(put, p)
	put(p+"nextn.eh_proj.weight", q8, 0.2, 0, 2*ncH, ncH)
	put(p+"nextn.enorm.weight", fp32, 0.1, 1, ncH)
	put(p+"nextn.hnorm.weight", fp32, 0.1, 1, ncH)
	put(p+"nextn.shared_head_norm.weight", fp32, 0.3, 4, ncH) // sure of itself
	path := filepath.Join(t.TempDir(), "mtp-tiny-nemochonk.gguf")
	require.NoError(t, os.WriteFile(path, createTestGGUF(t, map[string]any{
		"general.architecture": "nemochonk", "general.alignment": uint64(32), "nemochonk.block_count": uint32(ncLayers + 1), "nemochonk.nextn_predict_layers": uint32(1),
		"nemochonk.embedding_length": uint32(ncH), "nemochonk.vocab_size": uint32(ncVocab),
	}, *tensors), 0644))
	return path
}

// guess is what the draft head expects behind toks: up to w tokens, as long as it is sure of all of them together.
func (m *ncModel) guess(toks []int, w int) (draft []int) {
	p := fmt.Sprintf("blk.%d.", ncLayers)
	norm := func(x [][]float64, name string) [][]float64 {
		return ncRows(x, func(_ int, row []float64) []float64 { return ncRMS(row, m.t[p+name].v) })
	}
	add := func(a, b [][]float64) [][]float64 {
		return ncRows(a, func(t int, row []float64) []float64 {
			out := slices.Clone(row)
			for d, v := range b[t] {
				out[d] += v
			}
			return out
		})
	}
	h, toks, hold := m.hidden(toks)[:len(toks)-1], slices.Clone(toks), 1.0
	for len(draft) < w {
		var e [][]float64
		for _, tok := range toks[1:] {
			e = append(e, m.t["token_embd.weight"].v[tok*ncH:][:ncH])
		}
		e, n := norm(e, "nextn.enorm.weight"), norm(h, "nextn.hnorm.weight")
		x := m.linear(p+"nextn.eh_proj.weight", ncRows(e, func(t int, row []float64) []float64 { return append(slices.Clone(row), n[t]...) }))
		residual := add(x, m.attention(p, norm(x, "attn_norm.weight")))
		out := norm(add(residual, m.experts(p, norm(residual, "ffn_norm.weight"), norm(x, "ffn_pre_exp_norm.weight"))), "nextn.shared_head_norm.weight")
		h = append(h, out[len(out)-1])
		prob := ncSoftmax(m.t["output.weight"].mul(h[len(h)-1]))
		top, lead := ncTop(prob, 1)
		hold *= prob[top[0]]
		m.tied = min(m.tied, lead, math.Abs(hold-mtpConfidence))
		if hold < mtpConfidence {
			break
		}
		toks, draft = append(toks, top[0]), append(draft, top[0])
	}
	return draft
}

func (m *ncModel) forward(toks []int) [][]float64 { return m.linear("output.weight", m.hidden(toks)) }

// hidden is the normalised input of the LM head.
func (m *ncModel) hidden(toks []int) [][]float64 {
	var emb [][]float64
	for _, tok := range toks {
		emb = append(emb, m.t["token_embd.weight"].v[tok*ncH:][:ncH])
	}
	streams := make([][][]float64, ncStreams)
	for s := range streams {
		streams[s] = emb
	}
	read := func(weight, norm string) [][]float64 {
		return ncRows(emb, func(t int, _ []float64) []float64 {
			sum := make([]float64, ncH)
			for s, w := range m.t[weight].v {
				for d, v := range streams[s][t] {
					sum[d] += w * v
				}
			}
			return ncRMS(sum, m.t[norm].v)
		})
	}
	write := func(part string, u [][]float64) {
		mix, w, old := m.t[part+"_mix.weight"].v, m.t[part+"_write.weight"].v, slices.Clone(streams)
		for i := range streams {
			streams[i] = ncRows(u, func(t int, row []float64) []float64 {
				out := make([]float64, ncH)
				for d, v := range row {
					out[d] = w[i] * v
					for j := range old {
						out[d] += mix[i*ncStreams+j] * old[j][t][d]
					}
				}
				return out
			})
		}
	}
	for l := range ncLayers {
		p := fmt.Sprintf("blk.%d.", l)
		x := read(p+"hc_attn_read.weight", p+"attn_norm.weight")
		var shortcut [][]float64
		if ncFeed[l] == "moe" {
			shortcut = read(p+"hc_moe_read.weight", p+"ffn_pre_exp_norm.weight")
		}
		if ncAttention[l] {
			write(p+"hc_attn", m.attention(p, x))
		} else {
			write(p+"hc_attn", m.recurrence(p, x))
		}
		if ncFeed[l] == "" {
			continue
		}
		x = read(p+"hc_ffn_read.weight", p+"ffn_norm.weight")
		if ncFeed[l] == "moe" {
			write(p+"hc_ffn", m.experts(p, x, shortcut))
		} else {
			write(p+"hc_ffn", ncRows(x, func(_ int, row []float64) []float64 {
				return m.t[p+"ffn_down.weight"].mul(ncAct(m.t[p+"ffn_up.weight"].mul(row)))
			}))
		}
	}
	return read("hc_head_read.weight", "output_norm.weight")
}

// greedy returns n tokens, by how much each led, and the smallest lead of an expert or an attended token up to there.
func (m *ncModel) greedy(prompt []int, n int) (out []int, leads, tied []float64) {
	toks := slices.Clone(prompt)
	m.tied = math.Inf(1)
	for len(out) < n {
		lg := m.forward(toks)[len(toks)-1]
		top, lead := ncTop(lg, 1)
		toks, out, leads, tied = append(toks, top[0]), append(out, top[0]), append(leads, lead), append(tied, m.tied)
	}
	return out, leads, tied
}

// ncGreedy answers the prompts with the reference: the tokens, and how many of them are sure enough to be compared.
func ncGreedy(model *ncModel, prompts [][]int, newTokens int) (ids [][]int, sure []int) {
	for _, p := range prompts {
		out, leads, tied := model.greedy(p, newTokens)
		n := 0
		for n < newTokens && leads[n] > ncLead && tied[n] > ncLead/100 { // with another expert the answer is another one
			n++
		}
		ids, sure = append(ids, out), append(sure, n)
	}
	return ids, sure
}

func hasTokenPrefix(got string, want []int) bool { return strings.HasPrefix(got, tfDecode(want)) }

// TestNemoChonkGraphConfig runs whole generations: they are the only observable of the configuration.
func TestNemoChonkGraphConfig(t *testing.T) {
	path, model := writeTinyNemoChonkGGUF(t, 7, nil)
	prompts := ncPrompts()
	const newTokens = 12
	ids, sure := ncGreedy(model, prompts, newTokens)
	compared := 0
	for _, n := range sure {
		compared += n
	}
	require.Greater(t, compared, newTokens*len(prompts)/2)
	setForTest(t, &prefillTileForce, 8)
	check := func(t *testing.T, got []string) {
		t.Helper()
		for i := range got {
			require.True(t, hasTokenPrefix(got[i], ids[i][:sure[i]]), "prompt %d: want %q, got %q", i, tfDecode(ids[i][:sure[i]]), got[i])
		}
	}
	for _, platform := range tfSupportedPlatforms(t) {
		load := func(t *testing.T, o RunnerOptions) *ModelRunner {
			o.Platform = platform
			if o.KVBudgetBytes == 0 {
				o.KVBudgetBytes = 64 << 20
			}
			return loadMultiLayer(t, path, o)
		}
		for name, experts := range map[string]ExpertOptions{
			"by_the_rule": {}, "hot_warm": {VRAMBytes: 100 << 10}, "warm": {VRAMBytes: -1}, "cold": {VRAMBytes: -1, HostBytes: 100 << 10},
		} {
			t.Run(platform.String()+"/experts_"+name, func(t *testing.T) {
				check(t, tfRun(t, load(t, RunnerOptions{KVQuant: "fp32", Experts: experts}), prompts, newTokens))
			})
		}
		t.Run(platform.String()+"/several rows", func(t *testing.T) {
			batch := make([][]int32, len(prompts))
			for i, p := range prompts {
				batch[i] = toInt32(p)
			}
			got, err := load(t, RunnerOptions{KVQuant: "fp32"}).GenerateBatched(context.Background(), batch, text.SamplingConfig{TopP: 1}, newTokens, nil, nil, nil)
			require.NoError(t, err)
			check(t, got)
		})
		t.Run(platform.String()+"/a context of a million tokens", func(t *testing.T) {
			long, _ := writeTinyNemoChonkGGUF(t, 7, map[string]any{"nemochonk.context_length": uint32(1 << 20)})
			mr := loadMultiLayer(t, long, RunnerOptions{Platform: platform, KVQuant: "q8_0", KVBudgetBytes: 1 << 30, ContextLength: 1 << 20})
			// a quantized cache rounds more than the reference allows for: the same as in a short one
			assert.Equal(t, tfRun(t, load(t, RunnerOptions{KVQuant: "q8_0"}), prompts, newTokens), tfRun(t, mr, prompts, newTokens))
		})
		t.Run(platform.String()+"/drafts of a learner", func(t *testing.T) {
			mr := load(t, RunnerOptions{KVQuant: "fp32"})
			mr.AttachBrain(newStubBrain(t))
			mr.SpeculativeBrain, mr.DraftTokens = true, 8
			check(t, tfRun(t, mr, prompts, newTokens))
		})
	}
}

// ncExtractor opens a toy checkpoint.
func ncExtractor(t *testing.T) formats.LayerWeightExtractor {
	t.Helper()
	path, _ := writeTinyNemoChonkGGUF(t, 7, nil)
	return loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU}).Extractor
}

func TestCheckNemoChonk(t *testing.T) {
	cfg := ncExtractor(t).GetModelConfig()
	t.Run("the toy", func(t *testing.T) { assert.NoError(t, checkNemoChonk(cfg)) })
	for name, spoil := range map[string]func(c *formats.ModelConfig){
		"incomplete metadata": func(c *formats.ModelConfig) { c.HyperStreams = 0 },
		"router bias":         func(c *formats.ModelConfig) { n := *c.NemoChonk; n.LogitBias = true; c.NemoChonk = &n },
		"recurrence":          func(c *formats.ModelConfig) { c.SSMStateSize++ },
		"experts":             func(c *formats.ModelConfig) { c.RouterRenorm = false },
		"draft head":          func(c *formats.ModelConfig) { c.DraftLayers = 2 },
		"attention index":     func(c *formats.ModelConfig) { c.SparseTopK = 0 },
	} {
		t.Run(name, func(t *testing.T) {
			bad := cfg
			spoil(&bad)
			assert.ErrorContains(t, checkNemoChonk(bad), name)
		})
	}
}

func TestNemoChonkLayerTensors(t *testing.T) {
	cfg := ncExtractor(t).GetModelConfig()
	roles := func(l int, c formats.ModelConfig) (out []string) {
		for _, x := range nemoChonkLayerTensors(l, c) {
			out = append(out, x.role)
		}
		return out
	}
	t.Run("a recurrent layer reads its three matrices as one", func(t *testing.T) {
		var tight []string
		for _, x := range nemoChonkLayerTensors(0, cfg) {
			if x.tight {
				tight = append(tight, x.role)
			}
		}
		assert.Equal(t, []string{"attn_k.weight", "attn_v.weight", "ssm_beta.weight", "attn_gate.weight"}, tight)
	})
	t.Run("an attention layer has the index, a routed one the router", func(t *testing.T) {
		assert.Subset(t, roles(1, cfg), []string{"indexer.proj.weight", "ffn_gate_inp.weight", "ffn_latent_up.weight"})
		assert.NotContains(t, roles(3, cfg), "ffn_norm.weight", "it has no feed-forward block")
	})
	t.Run("the last layer reads the streams out", func(t *testing.T) {
		assert.Contains(t, roles(ncLayers-1, cfg), "output_norm.weight")
		assert.NotContains(t, roles(ncLayers-2, cfg), "output_norm.weight")
	})
	t.Run("the draft head has no streams", func(t *testing.T) {
		c := cfg
		c.BlockCount, c.DraftLayers = c.BlockCount+1, 1
		c.LayerIsLinearAttn, c.LayerIsMoE = append(slices.Clone(c.LayerIsLinearAttn), false), append(slices.Clone(c.LayerIsMoE), true)
		n := *c.NemoChonk
		n.LayerHasFFN, c.NemoChonk = append(slices.Clone(n.LayerHasFFN), true), &n
		got := roles(ncLayers, c)
		assert.Contains(t, got, "nextn.eh_proj.weight")
		assert.NotContains(t, got, "hc_attn_read.weight")
	})
}

func TestNemoChonkTensor_stored(t *testing.T) {
	ex := extractorMock(t, formats.ModelConfig{}, map[string]formats.TensorInfo{
		"native": {Dims: []uint64{32, 2}, Type: 8, Data: make([]byte, 68)},
		"other":  {Dims: []uint64{32, 2}, Type: 39, Data: make([]byte, 34)},
		"narrow": {Dims: []uint64{16, 4}, Type: 39, Data: make([]byte, 34)},
	})
	for name, c := range map[string]struct {
		t     nemoChonkTensor
		quant backend.QuantType
		bytes int64
		err   string
	}{
		"a format the kernels read stays": {nemoChonkTensor{name: "native", dims: [2]int64{32, 2}}, backend.QUANT_Q_8_0, 68, ""},
		"another becomes q8_0":            {nemoChonkTensor{name: "other", dims: [2]int64{32, 2}}, backend.QUANT_Q_8_0, formats.Q8_0BytesForElemCount(64), ""},
		"plain floats":                    {nemoChonkTensor{name: "native", dims: [2]int64{32, 2}, float: true}, backend.QUANT_FP_32, 256, ""},
		"missing":                         {nemoChonkTensor{name: "none"}, 0, 0, "is missing"},
		"another shape":                   {nemoChonkTensor{name: "native", dims: [2]int64{2, 32}}, 0, 0, "has shape"},
		"rows that q8_0 cannot hold":      {nemoChonkTensor{name: "narrow", dims: [2]int64{16, 4}}, backend.QUANT_FP_32, 256, ""},
	} {
		t.Run(name, func(t *testing.T) {
			_, kept, err := c.t.stored(ex, weightQuant{})
			if c.err != "" {
				assert.ErrorContains(t, err, c.err)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, c.quant, kept.quant)
			assert.Equal(t, c.bytes, kept.bytes)
		})
	}
}

func TestComputeNemoChonkLayout(t *testing.T) {
	ex := ncExtractor(t)
	cfg := ex.GetModelConfig()
	t.Run("tight tensors follow each other, the rest is aligned", func(t *testing.T) {
		for l := range ncLayers {
			lay, err := computeNemoChonkLayout(ex, l, cfg, weightQuant{})
			require.NoError(t, err)
			end := int64(0)
			for _, x := range nemoChonkLayerTensors(l, cfg) {
				_, kept, err := x.stored(ex, weightQuant{})
				require.NoError(t, err)
				want := end
				if !x.tight {
					want = alignBlob(end)
				}
				assert.Equal(t, want, lay.ExtraOffset(x.role), x.name)
				end = want + kept.bytes
			}
			assert.Equal(t, end, lay.TotalBytes)
			assert.Equal(t, lay.IsMoE, lay.RouterOffset >= 0)
			assert.Equal(t, lay.ExtraOffset("attn_q.weight"), lay.WqOffset)
		}
	})
	t.Run("matrices read as one need one format", func(t *testing.T) {
		mixed := &extractorSpec{cfg: cfg, tensors: map[string]formats.TensorInfo{}}
		for _, x := range nemoChonkLayerTensors(0, cfg) {
			info, ok := ex.GetTensorInfo(x.name)
			require.True(t, ok)
			if x.role == "attn_k.weight" {
				info.Type = 0
			}
			mixed.tensors[x.name] = info
		}
		_, err := computeNemoChonkLayout(mixed.mock(t), 0, cfg, weightQuant{})
		assert.ErrorContains(t, err, "attn_k.weight has another format")
	})
	t.Run("a configuration without a graph", func(t *testing.T) {
		_, err := computeNemoChonkLayout(ex, 0, formats.ModelConfig{}, weightQuant{})
		assert.ErrorContains(t, err, "incomplete metadata")
	})
}

func TestPackNemoChonkLayerData(t *testing.T) {
	ex := ncExtractor(t)
	cfg := ex.GetModelConfig()
	t.Run("every tensor at its place", func(t *testing.T) {
		lay, err := computeNemoChonkLayout(ex, 1, cfg, weightQuant{})
		require.NoError(t, err)
		blob, err := packNemoChonkLayerData(ex, 1, cfg, lay, weightQuant{})
		require.NoError(t, err)
		require.Len(t, blob, int(lay.TotalBytes))
		q, _ := ex.GetTensorInfo("blk.1.attn_q.weight")
		assert.Equal(t, q.Data, blob[lay.WqOffset:][:len(q.Data)], "a stored format is copied")
		proj, _ := ex.GetTensorInfo("blk.1.indexer.proj.weight")
		assert.Equal(t, proj.Data, blob[lay.ExtraOffset("indexer.proj.weight"):][:len(proj.Data)])
		mix, _ := ex.GetTensorInfo("blk.1.hc_attn_mix.weight")
		want := make([]byte, ncStreams*ncStreams*4)
		require.NoError(t, formats.DequantizeTensor(mix, want))
		assert.Equal(t, want, blob[lay.ExtraOffset("hc_attn_mix.weight"):][:len(want)], "bf16 becomes fp32")
	})
}

func TestDenseAttentionRange(t *testing.T) {
	t.Run("up to the number of selected tokens", func(t *testing.T) {
		assert.Equal(t, 12, denseAttentionRange(formats.ModelConfig{NemoChonk: &formats.NemoChonk{}, SparseTopK: 12}))
	})
	t.Run("everywhere without a selection", func(t *testing.T) {
		assert.Equal(t, math.MaxInt, denseAttentionRange(formats.ModelConfig{SparseTopK: 12}))
	})
}
