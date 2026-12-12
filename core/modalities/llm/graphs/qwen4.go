// Package graphs: Qwen4 MoE ("qwen4", Qwen/Qwen4-*), a port of transformers' modeling_qwen4_moe.py.
//
// The residual stream of a token is HCCount streams of HiddenDim floats (hyper-connections). Before every block a
// gated residual folds the streams into the block input:
//
//	xn    = grouped RMSNorm of the streams (one gain per stream, (1 + w))
//	mix   = sigmoid(up(silu(down(xn) / HCCount)))           per stream and channel
//	input = mean over the streams of mix * xn
//	inj   = 2 * sigmoid(inject(xn) / HCCount)                one weight per stream
//
// and after it the block output y is added back into every stream: stream s += inj[s] * y. The 1/HCCount factors are
// folded into the down and inject weights at load (qwen4Layout.go). The blocks are a Gated DeltaNet (with a sigmoid
// output gate) on linear-attention layers and gated-query attention on the others; every FFN is a routed MoE (softmax
// top-k, renormalized) plus a shared expert gated by sigmoid(shared_expert_gate(x)). The PLE layers first add a
// hashed n-gram embedding into the streams (its lookup runs on the host, qwen4PLE.go). After the last layer a final
// mixer (a gated residual without the inject) gives the row the LM head reads; there is no final norm.
//
// Full attention is QSA sparse attention: next to every full-attention layer the KV pool holds an index layer (see
// Qwen4KVSpec), whose compressed group keys let each query keep its IndexerBudget/IndexerCompress best groups of
// IndexerCompress positions plus the incomplete tail group. A query with no more complete groups than that attends to
// everything, so up to IndexerBudget+IndexerCompress-1 tokens of context it is exact causal attention.
package graphs

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// Qwen4Config carries the Qwen4 architecture facts of one dispatch.
type Qwen4Config struct {
	HiddenDim, Streams, LowRank          int
	NHeads, NKVHeads, HeadDim, RotaryDim int
	RopeTheta                            float32
	NumVHeads, NumKHeads, DeltaHeadDim   int
	NumExperts, TopK, ExpertInter        int
	SharedInter                          int
	ExpertMatBytes                       uint32
	// ExpertQuant is the format of the routed expert units: QUANT_Q_4_1 (gate, up and down back to back) or
	// QUANT_MOE_TIER (a header naming each projection's format, backend.MoETierUnit).
	ExpertQuant gprogram.VMQuantType
	// ExpertRotation is non-nil when the routed experts are stored Hadamard-folded (the ternary GGUF): their gate/up
	// input and their down input are rotated first, the router still reads the plain rows.
	ExpertRotation *blocks.ActivationRotation
	PLELayers      []int
	PLEEmbedDim    int
	// ConvTaps is the width of every stored convolution: the dilated PLE one spread out, the DeltaNet one zero-padded
	// to the same width, so every history site holds the same floats per sequence (both convolve 2048*4 channels)
	// and a dispatch over sequences lo.. addresses them by shifting the pool, like every other per-sequence pool.
	ConvTaps                       int
	IndexerHeads, IndexerHeadDim   int
	IndexerBudget, IndexerCompress int
	RMSNormEPS                     float32
	LayerIsLinearAttn              []bool

	FallbackQuant gprogram.VMQuantType
	BatchB        int // sequences of the dispatch
	RowsPerSeq    int // rows (positions) per sequence
	KVSlots       KVSlots
	PoolBatch     int // sequences the KV and recurrent pools are laid out for (>= BatchB; 0 = BatchB)
}

// groupStride is the score row of one query: one entry per compression group the context can hold.
func (c Qwen4Config) groupStride() int { return max(int(c.KVSlots)/max(c.IndexerCompress, 1), 1) }

// Qwen4KVSpec lays out the KV pool of Qwen4: every full-attention layer l keeps its K/V region, and layer
// L+l (L the layer count) is l's index layer, one head of IndexerHeadDim floats per position. Its K plane holds the
// raw index key of every position, its V plane, at the last position of every complete group, the group's key.
func Qwen4KVSpec(c Qwen4Config, slots KVSlots, batch int) kvlayout.Spec {
	L := len(c.LayerIsLinearAttn)
	spec := kvSpec(slots, batch, 2*L, c.NKVHeads, c.HeadDim)
	spec.HasKV = func(l int) bool { return !c.LayerIsLinearAttn[l%L] }
	spec.KVHeadsFor = func(l int) int {
		if l >= L {
			return 1
		}
		return c.NKVHeads
	}
	spec.HeadDimFor = func(l int) int {
		if l >= L {
			return c.IndexerHeadDim
		}
		return c.HeadDim
	}
	return spec
}

// HasPLE reports whether layer l carries a per-layer n-gram embedding.
func (c Qwen4Config) HasPLE(l int) bool { return c.pleIndex(l) >= 0 }

// pleIndex is l's place in PLELayers, -1 for a layer without one.
func (c Qwen4Config) pleIndex(l int) int {
	for i, p := range c.PLELayers {
		if p == l {
			return i
		}
	}
	return -1
}

// rows is the row count of the dispatch.
func (c Qwen4Config) rows() int { return max(c.BatchB, 1) * max(c.RowsPerSeq, 1) }

// poolBatch is the sequence count the pools are laid out for.
func (c Qwen4Config) poolBatch() int { return max(c.PoolBatch, c.BatchB, 1) }

// ConvDim is the channel count of a DeltaNet convolution (Q, K and V side by side).
func (c Qwen4Config) ConvDim() int { return 2*c.NumKHeads*c.DeltaHeadDim + c.NumVHeads*c.DeltaHeadDim }

// StateFloats is the DeltaNet state of one sequence in one layer.
func (c Qwen4Config) StateFloats() uint64 {
	return uint64(c.NumVHeads * c.DeltaHeadDim * c.DeltaHeadDim)
}

// HistFloats is one convolution history of one sequence (DeltaNet and PLE alike).
func (c Qwen4Config) HistFloats() uint64 { return uint64(c.ConvDim() * (c.ConvTaps - 1)) }

// Qwen4StateSite is one per-sequence region of a recurrent pool: region b starts at Off + b*PerSeq floats.
type Qwen4StateSite struct {
	Layer  int
	Hist   bool // in the history pool (else the state pool)
	PLE    bool // the PLE convolution history (else the DeltaNet state or convolution history)
	Off    uint64
	PerSeq uint64
}

// Qwen4StateLayout lays out the two recurrent pools for batch sequences: per linear-attention layer its DeltaNet
// state (state pool) and convolution history (history pool), per PLE layer its convolution history (history pool).
// Each site holds batch regions back to back, the layout gated_delta_rule_kernel and causal_conv1d_silu_kernel
// address.
func Qwen4StateLayout(c Qwen4Config, batch int) (sites []Qwen4StateSite, stateFloats, histFloats uint64) {
	batch = max(batch, 1)
	perS, perH := c.StateFloats(), c.HistFloats()
	for l, lin := range c.LayerIsLinearAttn {
		if c.HasPLE(l) {
			sites = append(sites, Qwen4StateSite{Layer: l, Hist: true, PLE: true, Off: histFloats, PerSeq: perH})
			histFloats += uint64(batch) * perH
		}
		if !lin {
			continue
		}
		sites = append(sites, Qwen4StateSite{Layer: l, Off: stateFloats, PerSeq: perS})
		stateFloats += uint64(batch) * perS
		sites = append(sites, Qwen4StateSite{Layer: l, Hist: true, Off: histFloats, PerSeq: perH})
		histFloats += uint64(batch) * perH
	}
	return sites, stateFloats, histFloats
}

// qwen4SiteOff is where layer l's site of one kind starts.
func qwen4SiteOff(sites []Qwen4StateSite, l int, hist, ple bool) uint64 {
	for _, s := range sites {
		if s.Layer == l && s.Hist == hist && s.PLE == ple {
			return s.Off
		}
	}
	return 0
}

// Qwen4Scratch holds the float offsets of the activation scratch of one dispatch, laid out after the regions of the
// memory plan it was made from (which must carry the MoE regions, gengine.ActivationMemoryPlan.WithMoE).
type Qwen4Scratch struct {
	Hidden                                    uint64 // mem.HiddenIn: the embedded rows in, the mixed rows out
	Hyper, HN, Down, Mix, Mixed, Inj, Zero, Y uint64
	QGateRaw, Q, Gate, K, V, Partials, Attn   uint64
	IQ, IK, Scores, Sel                       uint64 // QSA: index queries and keys, group scores, selections
	QKVRaw, QKVConv, QKVPlanar, Beta, Alpha   uint64
	Z, DeltaOut                               uint64
	MoEOut, SG, SU, SY, SGate                 uint64
	XRot                                      uint64 // the rotated expert input (Qwen4Config.ExpertRotation)
	PLEEmb, PK, PV, PQ, GV, GVN, PConv        uint64 // PLEEmb: rows embeddings per PLE layer, in PLELayers order
	TotalFloats                               uint64
}

// CreateQwen4Scratch lays out the scratch of c's dispatch after mem.
func CreateQwen4Scratch(c Qwen4Config, mem gengine.ActivationMemoryPlan) Qwen4Scratch {
	rows := uint64(c.rows())
	H, HS := uint64(c.HiddenDim), uint64(c.HiddenDim*c.Streams)
	s := Qwen4Scratch{Hidden: mem.HiddenIn}
	cur := uint64(mem.TotalAllocFloats)
	take := func(n uint64) uint64 {
		off := (cur + 63) &^ 63
		cur = off + n
		return off
	}
	qd := rows * uint64(c.NHeads*c.HeadDim)
	kd := rows * uint64(c.NKVHeads*c.HeadDim)
	keyDim, valDim := uint64(c.NumKHeads*c.DeltaHeadDim), uint64(c.NumVHeads*c.DeltaHeadDim)
	convDim := 2*keyDim + valDim
	nv := uint64(c.NumVHeads)
	s.Hyper = take(rows * HS)
	s.HN = take(rows * HS)
	s.Down = take(rows * uint64(c.LowRank))
	s.Mix = take(rows * HS)
	s.Mixed = take(rows * H)
	s.Inj = take(rows * uint64(c.Streams))
	s.Zero = take(rows * H)
	s.Y = take(rows * H)
	s.QGateRaw = take(2 * qd)
	s.Q = take(qd)
	s.Gate = take(qd)
	s.K = take(kd)
	s.V = take(kd)
	s.Partials = take(rows * uint64(c.NHeads*16*(c.HeadDim+2)))
	s.Attn = take(qd)
	s.IQ = take(rows * uint64(c.IndexerHeads*c.IndexerHeadDim))
	s.IK = take(rows * uint64(c.IndexerHeadDim))
	s.Scores = take(rows * uint64(c.groupStride()))
	s.Sel = take(2 * rows)
	s.QKVRaw = take(rows * convDim)
	s.QKVConv = take(rows * convDim)
	// Q, K, V planar, then beta, alpha and z: one contiguous block, the OP_GATED_DELTA_RULE operand layout.
	s.QKVPlanar = take(rows*convDim + 2*rows*nv + rows*valDim)
	s.Beta = s.QKVPlanar + rows*convDim
	s.Alpha = s.Beta + rows*nv
	s.Z = s.Alpha + rows*nv
	s.DeltaOut = take(rows * valDim)
	s.MoEOut = take(rows * H)
	s.SG = take(rows * uint64(max(c.SharedInter, 1)))
	s.SU = take(rows * uint64(max(c.SharedInter, 1)))
	s.SY = take(rows * H)
	s.SGate = take(rows)
	if c.ExpertRotation != nil {
		s.XRot = take(rows * H)
	}
	if len(c.PLELayers) > 0 {
		s.PLEEmb = take(uint64(len(c.PLELayers)) * rows * uint64(c.PLEEmbedDim))
		s.PK = take(rows * HS)
		s.PV = take(rows * H)
		s.PQ = take(rows * HS)
		s.GV = take(rows * HS)
		s.GVN = take(rows * HS)
		s.PConv = take(rows * HS)
	}
	s.TotalFloats = cur
	return s
}

// qwen4Layer resolves the weight offsets of one layer.
type qwen4Layer struct {
	base   uint64
	layout gkvcache.TransformerWeightsLayout
	fb     gprogram.VMQuantType
}

// off is the absolute weight offset of role, false when the layer has none.
func (w qwen4Layer) off(role string) (uint64, bool) {
	o := w.layout.ExtraOffset(role)
	if o < 0 {
		return 0, false
	}
	return w.base + uint64(o), true
}

// quant is the stored format of role.
func (w qwen4Layer) quant(role string) gprogram.VMQuantType {
	return blocks.ToVMQuant(w.layout.Extra[role].Quant, w.fb)
}

// qwen4Builder emits the program of one dispatch.
type qwen4Builder struct {
	c       Qwen4Config
	s       Qwen4Scratch
	mem     gengine.ActivationMemoryPlan
	rows    int
	kvOff   map[int]uint64
	kvTotal uint64
	sites   []Qwen4StateSite
	err     error
}

// w returns the offset of role in layer w, recording an error when the layer has none.
func (qb *qwen4Builder) w(w qwen4Layer, role string) uint64 {
	o, ok := w.off(role)
	if !ok && qb.err == nil {
		qb.err = fmt.Errorf("qwen4: layer %d has no %s", w.layout.RefKVLayer, role)
	}
	return o
}

// gemm emits one projection of role (GEMV for a single row).
func (qb *qwen4Builder) gemm(b *gprogram.ProgramBuilder, w qwen4Layer, role string, in, out uint64, k, n int) *gprogram.ProgramBuilder {
	return inklingGEMM(b, in, qb.w(w, role), out, qb.rows, k, n, w.quant(role))
}

// mixIn emits the gated residual of prefix p (attn_hc, mlp_hc or out_hc): s.Mixed = the block input, and with inject
// s.Inj = the stream logits of the injection.
func (qb *qwen4Builder) mixIn(b *gprogram.ProgramBuilder, w qwen4Layer, p string, inject bool) *gprogram.ProgramBuilder {
	c, s, rows := qb.c, qb.s, qb.rows
	HS := c.HiddenDim * c.Streams
	b = b.RMSNormGrouped(s.Hyper, qb.w(w, p+"_norm"), s.HN, rows, c.Streams, c.HiddenDim, c.RMSNormEPS, 0)
	b = qb.gemm(b, w, p+"_down", s.HN, s.Down, HS, c.LowRank)
	b = b.SiLU(s.Down, s.Down, rows*c.LowRank)
	b = qb.gemm(b, w, p+"_up", s.Down, s.Mix, c.LowRank, HS)
	b = b.HCMix(s.HN, s.Mix, s.Mixed, rows, c.Streams, c.HiddenDim)
	if inject {
		b = qb.gemm(b, w, p+"_inject", s.HN, s.Inj, HS, c.Streams)
	}
	return b
}

// inject adds the block output s.Y into every stream with the weights of the last mixIn.
func (qb *qwen4Builder) inject(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
	return b.SigmoidGatedAdd(qb.s.Y, qb.s.Inj, qb.s.Hyper, qb.rows, qb.c.Streams, qb.c.HiddenDim, 2)
}

// ple adds layer l's n-gram embedding (s.PLEEmb, uploaded by the host) into the streams.
func (qb *qwen4Builder) ple(b *gprogram.ProgramBuilder, w qwen4Layer, l int) *gprogram.ProgramBuilder {
	c, s, rows := qb.c, qb.s, qb.rows
	H, HS, E := c.HiddenDim, c.HiddenDim*c.Streams, c.PLEEmbedDim
	emb := s.PLEEmb + uint64(c.pleIndex(l)*rows*E)
	b = qb.gemm(b, w, "ple_key", emb, s.PK, E, HS)
	b = b.RMSNormGrouped(s.PK, qb.w(w, "ple_norm_key"), s.PK, rows, c.Streams, H, c.RMSNormEPS, 0)
	b = qb.gemm(b, w, "ple_value", emb, s.PV, E, H)
	b = b.RMSNormGrouped(s.Hyper, qb.w(w, "ple_norm_query"), s.PQ, rows, c.Streams, H, c.RMSNormEPS, 0)
	b = b.PLENgramGate(s.PK, s.PQ, s.PV, s.GV, rows, c.Streams, H)
	b = b.RMSNormGrouped(s.GV, qb.w(w, "ple_norm_conv"), s.GVN, rows, c.Streams, H, c.RMSNormEPS, 0)
	b = b.CausalConv1DSiLU(s.GVN, qb.w(w, "ple_conv"), qwen4SiteOff(qb.sites, l, true, true), s.PConv, rows, HS, c.ConvTaps, max(c.RowsPerSeq, 1))
	b = b.ElementwiseAdd(s.Hyper, s.GV, s.Hyper, rows*HS)
	return b.ElementwiseAdd(s.Hyper, s.PConv, s.Hyper, rows*HS)
}

// attention emits the gated-query attention of full-attention layer l: s.Mixed in, s.Y out.
func (qb *qwen4Builder) attention(b *gprogram.ProgramBuilder, w qwen4Layer, l int) *gprogram.ProgramBuilder {
	c, s, rows := qb.c, qb.s, qb.rows
	H, nh, nkv, hd := c.HiddenDim, c.NHeads, c.NKVHeads, c.HeadDim
	kOff := qb.kvOff[l]
	vOff := qb.kvTotal + kOff
	b = qb.gemm(b, w, "attn_q", s.Mixed, s.QGateRaw, H, 2*nh*hd)
	b = b.DeinterleaveHalves(s.QGateRaw, s.Q, s.Gate, rows, nh, hd)
	b = qb.gemm(b, w, "attn_k", s.Mixed, s.K, H, nkv*hd)
	b = qb.gemm(b, w, "attn_v", s.Mixed, s.V, H, nkv*hd)
	b = b.QKVNorm(s.Q, s.K, 0, qb.w(w, "attn_q_norm"), qb.w(w, "attn_k_norm"), rows*nh, rows*nkv, hd, c.RMSNormEPS, 0)
	b = b.RoPEAdvanced(s.Q, s.K, nh, nkv, hd, gprogram.RoPEConfig{
		Mode: gprogram.RO_PE_NEO_X, RotaryDim: c.RotaryDim, ThetaBase: c.RopeTheta, BatchedDecode: true,
	})
	b = blocks.RotateForQuantizedKV(b, s.Q, rows, nh, hd)
	b = blocks.RotateForQuantizedKV(b, s.K, rows, nkv, hd)
	b = blocks.RotateForQuantizedKV(b, s.V, rows, nkv, hd)
	b = b.KVStoreBatchedDecode(s.K, s.V, kOff, vOff, nkv, hd, 0, false)
	b = qb.indexer(b, w, l)
	scale := float32(1 / math.Sqrt(float64(hd)))
	b = b.FlashAttentionQSA(s.Q, kOff, vOff, s.Attn, s.Partials, rows, nh, nkv, hd, scale, s.Scores, s.Sel, c.groupStride(), c.IndexerCompress)
	b = blocks.RotateForQuantizedKV(b, s.Attn, rows, nh, hd)
	b = b.Sigmoid(s.Gate, s.Gate, rows*nh*hd)
	b = b.ElementwiseMul(s.Attn, s.Gate, s.Attn, rows*nh*hd)
	return qb.gemm(b, w, "attn_output", s.Attn, s.Y, nh*hd, H)
}

// indexer emits the QSA indexer of full-attention layer l: the index query and key of every row from s.Mixed, the raw
// key stored in l's index layer, the keys of the groups the rows complete, the group scores and the selection
// (s.Scores, s.Sel) the attention reads.
func (qb *qwen4Builder) indexer(b *gprogram.ProgramBuilder, w qwen4Layer, l int) *gprogram.ProgramBuilder {
	c, s, rows := qb.c, qb.s, qb.rows
	H, ih, ihd, G := c.HiddenDim, c.IndexerHeads, c.IndexerHeadDim, c.IndexerCompress
	kOff := qb.kvOff[len(c.LayerIsLinearAttn)+l]
	vOff := qb.kvTotal + kOff
	b = qb.gemm(b, w, "idx_q", s.Mixed, s.IQ, H, ih*ihd)
	b = qb.gemm(b, w, "idx_k", s.Mixed, s.IK, H, ihd)
	b = b.RMSNormGrouped(s.IQ, qb.w(w, "idx_q_norm"), s.IQ, rows*ih, 1, ihd, c.RMSNormEPS, 0)
	b = b.RoPEAdvanced(s.IQ, s.IK, ih, 0, ihd, gprogram.RoPEConfig{
		Mode: gprogram.RO_PE_NEO_X, RotaryDim: c.RotaryDim, ThetaBase: c.RopeTheta, BatchedDecode: true,
	})
	b = b.KVStoreBatchedDecode(s.IK, s.IK, kOff, vOff, 1, ihd, 0, false)
	b = b.QSAGroupKey(kOff, vOff, qb.w(w, "idx_k_norm"), rows, G, ihd, c.RotaryDim, c.RMSNormEPS, c.RopeTheta, 0)
	b = b.QSAScore(s.IQ, vOff, s.Scores, rows, ih, ihd, G, c.groupStride(), float32(1/math.Sqrt(float64(ihd))))
	return b.QSASelect(s.Scores, s.Sel, rows, G, c.groupStride(), c.IndexerBudget/G)
}

// deltaNet emits the Gated DeltaNet of linear-attention layer l: s.Mixed in, s.Y out.
func (qb *qwen4Builder) deltaNet(b *gprogram.ProgramBuilder, w qwen4Layer, l int) *gprogram.ProgramBuilder {
	c, s, rows := qb.c, qb.s, qb.rows
	H, hd := c.HiddenDim, c.DeltaHeadDim
	keyDim, valDim := c.NumKHeads*hd, c.NumVHeads*hd
	convDim := 2*keyDim + valDim
	rps := max(c.RowsPerSeq, 1)
	b = qb.gemm(b, w, "ssm_alpha", s.Mixed, s.Alpha, H, c.NumVHeads)
	b = qb.gemm(b, w, "ssm_beta", s.Mixed, s.Beta, H, c.NumVHeads)
	b = qb.gemm(b, w, "ssm_qkv", s.Mixed, s.QKVRaw, H, convDim)
	b = qb.gemm(b, w, "ssm_z", s.Mixed, s.Z, H, valDim)
	b = b.CausalConv1DSiLU(s.QKVRaw, qb.w(w, "ssm_conv"), qwen4SiteOff(qb.sites, l, true, false), s.QKVConv, rows, convDim, c.ConvTaps, rps)
	b = b.DeinterleaveQKV(s.QKVConv, s.QKVPlanar, rows, keyDim, valDim)
	qOff := s.QKVPlanar
	kOff := qOff + uint64(rows*keyDim)
	b = b.L2NormQK(qOff, rows, c.NumKHeads, hd, 1e-6)
	b = b.L2NormQK(kOff, rows, c.NumKHeads, hd, 1e-6)
	b = b.Scale(qOff, qOff, rows*keyDim, float32(1/math.Sqrt(float64(hd))))
	b = b.GatedDeltaRule(qwen4SiteOff(qb.sites, l, false, false), qOff, qb.w(w, "ssm_a_dt_norm"), s.DeltaOut, max(c.BatchB, 1), rps,
		c.NumVHeads, c.NumKHeads, hd, c.RMSNormEPS, backend.DELTANET_GATE_SIGMOID)
	return qb.gemm(b, w, "ssm_out", s.DeltaOut, s.Y, valDim, H)
}

// moe emits the routed experts and the gated shared expert of layer l: s.Mixed in, s.Y out.
func (qb *qwen4Builder) moe(b *gprogram.ProgramBuilder, w qwen4Layer, l int) *gprogram.ProgramBuilder {
	c, s, m, rows := qb.c, qb.s, qb.mem, qb.rows
	H := c.HiddenDim
	b = b.MoERouteFromHidden(s.Mixed, qb.w(w, "ffn_gate_inp"), m.MoELogits, m.MoEScratch, rows, c.NumExperts, H, c.TopK, gprogram.MOE_ROUTE_RENORM, 1, l)
	x := s.Mixed
	if c.ExpertRotation != nil {
		x = s.XRot
		b = c.ExpertRotation.ForwardTo(b, s.Mixed, x, rows, H)
	}
	b = b.MoEGateUp(x, m.MoEAct, m.MoEScratch, rows, H, c.ExpertInter, c.TopK, c.ExpertMatBytes, l, c.NumExperts, c.ExpertQuant)
	b = c.ExpertRotation.Forward(b, m.MoEAct, rows*c.TopK, c.ExpertInter)
	b = b.MoEDown(m.MoEAct, m.MoEY, m.MoEScratch, rows, c.ExpertInter, H, c.TopK, c.ExpertMatBytes, l, c.NumExperts, c.ExpertQuant)
	b = b.MoECombine(m.MoEY, 0, s.Zero, s.Y, m.MoEScratch, rows, H, c.TopK, false)
	if c.SharedInter <= 0 {
		return b
	}
	b = qb.gemm(b, w, "shexp_gate", s.Mixed, s.SG, H, c.SharedInter)
	b = qb.gemm(b, w, "shexp_up", s.Mixed, s.SU, H, c.SharedInter)
	b = b.SwiGLU(s.SG, s.SU, s.SG, rows*c.SharedInter)
	b = qb.gemm(b, w, "shexp_down", s.SG, s.SY, c.SharedInter, H)
	b = qb.gemm(b, w, "shexp_gate_inp", s.Mixed, s.SGate, H, 1)
	return b.SigmoidGatedAdd(s.SY, s.SGate, s.Y, rows, 1, H, 1)
}

// qwen4Stack is the forward pass as pieces: the prologue (the embedded rows into every stream), one function per
// layer, and the epilogue (the final mixer, leaving the row the LM head reads in mem.HiddenIn).
func qwen4Stack(
	mem gengine.ActivationMemoryPlan,
	c Qwen4Config,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
) (pre, tail func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder, steps []func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder, errp *error, err error) {
	numLayers := len(c.LayerIsLinearAttn)
	if c.ExpertQuant != gprogram.QUANT_Q_4_1 && c.ExpertQuant != gprogram.QUANT_MOE_TIER {
		return nil, nil, nil, nil, fmt.Errorf("qwen4: expert format %d is neither q4_1 nor the tiered units", c.ExpertQuant)
	}
	if c.Streams < 1 || c.LowRank < 1 || c.NumExperts < 1 || c.TopK < 1 || c.ExpertMatBytes == 0 || numLayers == 0 {
		return nil, nil, nil, nil, fmt.Errorf("qwen4: incomplete architecture config %+v", c)
	}
	if len(c.PLELayers) > 0 && c.ConvDim() != c.Streams*c.HiddenDim {
		return nil, nil, nil, nil, fmt.Errorf("qwen4: the PLE convolution (%d channels) and the DeltaNet one (%d) differ, their histories cannot share one stride", c.Streams*c.HiddenDim, c.ConvDim())
	}
	if len(layouts) < numLayers {
		return nil, nil, nil, nil, fmt.Errorf("qwen4: %d layer layouts for %d layers", len(layouts), numLayers)
	}
	if c.IndexerHeads < 1 || c.IndexerHeadDim < 1 || c.IndexerCompress < 1 || c.IndexerBudget < c.IndexerCompress {
		return nil, nil, nil, nil, fmt.Errorf("qwen4: incomplete QSA indexer config %+v", c)
	}
	kv := kvlayout.Build(Qwen4KVSpec(c, c.KVSlots, c.poolBatch()))
	kvOff, kvTotal := kv.KOffsetMap, kv.TotalKFloats
	sites, _, _ := Qwen4StateLayout(c, c.poolBatch())
	qb := &qwen4Builder{c: c, s: CreateQwen4Scratch(c, mem), mem: mem, rows: c.rows(), kvOff: kvOff, kvTotal: kvTotal, sites: sites}
	s, rows := qb.s, qb.rows
	H := c.HiddenDim
	layer := func(l int) qwen4Layer {
		return qwen4Layer{base: LayerBase(residentLayers, layerLogicalOffsets, l), layout: layouts[l], fb: c.FallbackQuant}
	}

	pre = func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
		// Zeros derived from the (finite) embedded rows every dispatch, so no host zeroing has to track which shape last
		// used the pool: the MoE combine adds onto them, and with zero logits the gated add copies the row into every
		// stream (2 * sigmoid(0) = 1, exactly).
		b = b.Scale(s.Hidden, s.Zero, rows*H, 0)
		for st := 0; st < c.Streams; st++ {
			b = b.Scale(s.Hidden, s.Hyper+uint64(st*rows*H), rows*H, 0)
		}
		return b.SigmoidGatedAdd(s.Hidden, s.Zero, s.Hyper, rows, c.Streams, H, 2)
	}
	tail = func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
		b = qb.mixIn(b, layer(0), "out_hc", false)
		return b.Scale(s.Mixed, s.Hidden, rows*H, 1)
	}
	for l := 0; l < numLayers; l++ {
		l := l
		steps = append(steps, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			w := layer(l)
			if c.HasPLE(l) {
				b = qb.ple(b, w, l)
			}
			b = qb.mixIn(b, w, "attn_hc", true)
			if c.LayerIsLinearAttn[l] {
				b = qb.deltaNet(b, w, l)
			} else {
				b = qb.attention(b, w, l)
			}
			b = qb.inject(b)
			b = qb.mixIn(b, w, "mlp_hc", true)
			b = qb.moe(b, w, l)
			return qb.inject(b)
		})
	}
	return pre, tail, steps, &qb.err, nil
}

// BuildQwen4BatchedKernel builds the whole Qwen4 forward pass of one dispatch into b.
func BuildQwen4BatchedKernel(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	c Qwen4Config,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
) (*gprogram.ProgramBuilder, error) {
	pre, tail, steps, errp, err := qwen4Stack(mem, c, layouts, residentLayers, layerLogicalOffsets)
	if err != nil {
		return b, err
	}
	b = pre(b)
	if n := layersToBuild(len(steps)); n < len(steps) {
		steps = steps[:n]
	}
	for _, step := range steps {
		b = step(b)
		if *errp != nil {
			return b, *errp
		}
	}
	return tail(b), *errp
}

// BuildQwen4LayeredKernel builds one program per layer, what a streamed model replays.
func BuildQwen4LayeredKernel(
	mem gengine.ActivationMemoryPlan,
	c Qwen4Config,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
) (gengine.LayeredPrograms, error) {
	pre, tail, steps, errp, err := qwen4Stack(mem, c, layouts, residentLayers, layerLogicalOffsets)
	if err != nil {
		return gengine.LayeredPrograms{}, err
	}
	lp, err := BuildLayered(len(steps), pre, func(b *gprogram.ProgramBuilder, i int) *gprogram.ProgramBuilder {
		return steps[i](b)
	}, tail)
	if err != nil {
		return lp, err
	}
	return lp, *errp
}
