package graphs

import (
	"math"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// NemoChonk (Mistral 5 Nano): a hybrid of gated delta products (a linear recurrence) and full attention in which
//
//   - the residual is Streams parallel streams. A block reads their weighted sum, normalised; afterwards the streams are mixed with each other
//     and the output is added to each with a weight of its own.
//   - most layers have routed experts without a gate matrix. They work in a narrow latent space; the router and the way into that space read
//     the streams as they were in front of the layer's mixer.
//   - attention has no positions. Beyond Sparse.TopK tokens it sees only the tokens an index picks (block size 1).
//
// Weights are located through layout.Extra (see llm.nemoChonkLayerTensors for the roles).

// NemoChonkConfig bundles NemoChonkStack's per-call parameters.
type NemoChonkConfig struct {
	formats.NemoChonk
	HiddenDim, Streams                 int
	NHeads, NKVHeads, HeadDim          int
	DeltaHeads, ConvKernel             int
	DenseInter, SharedInter            int
	NumExperts, TopK, ExpertInter      int
	RouterScale                        float32
	Experts                            []blocks.ExpertFormat // per layer
	IsMoE, IsLinear                    []bool                // per layer, the draft head behind the trunk included
	BatchB, RowsPerSeq                 int
	Sparse                             TokenIndex
	KVSlots                            KVSlots
	PoolBatch                          int  // sequences the KV pool is laid out for (>= BatchB; 0 = BatchB)
	Keep                               bool // keep what went into the recurrences, for NemoChonkRewind
	Select                             bool // attend the selected tokens only; false = dense attention, the same result up to Sparse.TopK tokens
	DeltaStateOffsets, DeltaHistOffset map[int]uint64
}

func (c NemoChonkConfig) rows() int { return max(1, c.BatchB*c.RowsPerSeq) }

// TokenIndex is the attention index of a model that attends to single tokens: Heads queries of KeyDim floats score every stored key, the
// TopK best tokens are kept.
type TokenIndex struct {
	Heads, KeyDim, TopK int
}

// NemoChonkKVSpec lays out the KV pool: every attention layer l keeps its K/V region, and layer L+l (L the layer count) is l's index
// layer, one head of KeyDim floats per position, as in Qwen4KVSpec.
func NemoChonkKVSpec(c NemoChonkConfig, slots KVSlots, batch int) kvlayout.Spec {
	return indexedKVSpec(c.IsLinear, slots, batch, c.NKVHeads, c.HeadDim, c.Sparse.KeyDim)
}

// Delta is the shape of the recurrence without its offsets.
func (c NemoChonkConfig) Delta() gprogram.DeltaProduct {
	return gprogram.DeltaProduct{Heads: c.DeltaHeads, Updates: c.Updates, DecayMin: c.DecayMin}
}

// NemoChonkScratch holds the activation-pool float offsets of the graph for one dispatch shape. Attention, recurrence and feed-forward share memory.
type NemoChonkScratch struct {
	HiddenIn uint64 // [rows, H]: the token embeddings on entry, the normalised head input on exit

	streams, in, shortcut, out uint64

	q, k, v, scores, attnOut                      uint64
	idxKey, idxNormed, idxQuery, idxWeights, mask uint64

	mixRaw, mixed, ctrl, delta uint64
	kept                       uint64 // [layers, rows, MixedDim + ControlDim] with NemoChonkConfig.Keep

	act, shared, latent, routed                 uint64
	moeLogits, moeScratch, expertAct, expertOut uint64

	TotalFloats uint64
}

// taker hands out memory for values of every row from *cur on.
func (c NemoChonkConfig) taker(cur *uint64) func(perRow int) uint64 {
	return func(perRow int) uint64 {
		at := *cur
		*cur = (at + intconv.To[uint64](c.rows())*intconv.To[uint64](perRow) + 63) / 64 * 64
		return at
	}
}

// CreateNemoChonkScratch lays out the scratch of cfg's dispatch shape.
func CreateNemoChonkScratch(cfg NemoChonkConfig) NemoChonkScratch {
	var s NemoChonkScratch
	var cur uint64
	take, H := cfg.taker(&cur), cfg.HiddenDim
	s.HiddenIn, s.streams = take(H), take(H*cfg.Streams)
	s.in, s.shortcut, s.out = take(H), take(H), take(H)
	s.blocks(cfg, cur)
	if cfg.Keep {
		s.kept = s.TotalFloats
		s.TotalFloats += uint64(len(cfg.IsMoE)) * cfg.keptFloats()
	}
	return s
}

// keptFloats is the room of one layer in NemoChonkScratch.kept.
func (c NemoChonkConfig) keptFloats() uint64 {
	d := c.Delta()
	return intconv.To[uint64](c.rows()*(d.MixedDim()+d.ControlDim())+63) / 64 * 64
}

// blocks lays out what the blocks need besides their inputs and outputs, from cur on.
func (s *NemoChonkScratch) blocks(cfg NemoChonkConfig, cur uint64) {
	take, rows := cfg.taker(&cur), cfg.rows()
	H := cfg.HiddenDim
	shared, end := cur, cur
	part := func(layout func()) {
		cur = shared
		layout()
		end = max(end, cur)
	}
	part(func() {
		qDim, kDim, sp := cfg.NHeads*cfg.HeadDim, cfg.NKVHeads*cfg.HeadDim, cfg.Sparse
		s.q, s.k, s.v, s.attnOut = take(qDim), take(kDim), take(kDim), take(qDim)
		s.idxKey = take(sp.KeyDim)
		if cfg.Select {
			s.idxNormed, s.idxQuery, s.idxWeights = take(H), take(sp.Heads*sp.KeyDim), take(sp.Heads)
			s.mask = take(gprogram.TokenMaskWords(int(cfg.KVSlots)))
			s.scores = cur
			cur += intconv.To[uint64](gprogram.TokenSelectRows(rows, int(cfg.KVSlots))*int(cfg.KVSlots)+63) / 64 * 64
		} else {
			s.scores = take(cfg.NHeads * 16 * (cfg.HeadDim + 2))
		}
	})
	part(func() {
		d := cfg.Delta()
		s.mixRaw, s.mixed, s.ctrl, s.delta = take(d.MixedDim()), take(d.MixedDim()), take(d.ControlDim()), take(d.Heads*gprogram.DELTA_PRODUCT_VALUE)
	})
	part(func() {
		s.act = take(max(cfg.DenseInter, cfg.SharedInter))
		s.shared, s.latent, s.routed = take(H), take(cfg.LatentDim), take(cfg.LatentDim)
		s.moeLogits, s.expertAct, s.expertOut = take(cfg.NumExperts), take(cfg.TopK*cfg.ExpertInter), take(cfg.TopK*cfg.LatentDim)
		s.moeScratch = cur
		cur += gprogram.MoEScratchLayout(rows, cfg.TopK).Floats
	})
	s.TotalFloats = end
}

// nemoChonkLayer emits one layer.
type nemoChonkLayer struct {
	cfg    NemoChonkConfig
	s      NemoChonkScratch
	layout gkvcache.TransformerWeightsLayout
	base   uint64
	index  int
	// kOff and vOff are the layer's planes in the KV pool, idxK and idxV those of its index layer.
	kOff, vOff, idxK, idxV uint64
}

func newNemoChonkLayer(cfg NemoChonkConfig, s NemoChonkScratch, layout gkvcache.TransformerWeightsLayout, base uint64, index int) *nemoChonkLayer {
	n := &nemoChonkLayer{cfg: cfg, s: s, layout: layout, base: base, index: index}
	if !cfg.IsLinear[index] {
		kv := kvlayout.Build(NemoChonkKVSpec(cfg, cfg.KVSlots, max(cfg.PoolBatch, cfg.BatchB, 1)))
		n.kOff, n.idxK = kv.KOffsets[index], kv.KOffsets[len(cfg.IsLinear)+index]
		n.vOff, n.idxV = kv.TotalKFloats+n.kOff, kv.TotalKFloats+n.idxK
	}
	return n
}

func (n *nemoChonkLayer) weight(role string) uint64 {
	return n.base + intconv.To[uint64](n.layout.Extra[role].Offset)
}

// gemm multiplies rows activations by the weight in a slot. The rows of slots packed right behind it follow when outDim covers them.
func (n *nemoChonkLayer) gemm(b *gprogram.ProgramBuilder, in uint64, role string, out uint64, inDim, outDim int) *gprogram.ProgramBuilder {
	return b.QuantizedGEMM(in, n.weight(role), out, n.cfg.rows(), inDim, outDim, ToVMQuant(n.layout.Extra[role].Quant, gprogram.QUANT_FP_32))
}

// read writes the normalised weighted sum of the streams to out.
func (n *nemoChonkLayer) read(b *gprogram.ProgramBuilder, weight, norm string, out uint64) *gprogram.ProgramBuilder {
	return b.StreamRead(n.s.streams, n.weight(weight), n.weight(norm), out, n.cfg.rows(), n.cfg.Streams, n.cfg.HiddenDim, n.layout.RMSNormEPS)
}

// write mixes the streams and adds the block output in s.out to them.
func (n *nemoChonkLayer) write(b *gprogram.ProgramBuilder, part string) *gprogram.ProgramBuilder {
	return b.StreamWrite(n.s.out, n.weight(part+"_mix.weight"), n.weight(part+"_write.weight"), n.s.streams, n.cfg.rows(), n.cfg.Streams, n.cfg.HiddenDim)
}

// unit is a feed-forward block of two matrices around the squared ReLU.
func (n *nemoChonkLayer) unit(b *gprogram.ProgramBuilder, up, down string, inter int, out uint64) *gprogram.ProgramBuilder {
	b = n.gemm(b, n.s.in, up, n.s.act, n.cfg.HiddenDim, inter)
	b = b.ClampedSquareReLU(n.s.act, n.cfg.rows(), inter, n.cfg.Activation)
	return n.gemm(b, n.s.act, down, out, inter, n.cfg.HiddenDim)
}

// remember stores what later tokens attend to: keys, values and the keys of the index.
func (n *nemoChonkLayer) remember(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
	c, s, sp, rows := n.cfg, n.s, n.cfg.Sparse, n.cfg.rows()
	H, kDim := c.HiddenDim, c.NKVHeads*c.HeadDim
	b = n.gemm(b, s.in, "attn_k.weight", s.k, H, kDim)
	b = n.gemm(b, s.in, "attn_v.weight", s.v, H, kDim)
	b = b.KVStoreBatchedDecode(s.k, s.v, n.kOff, n.vOff, c.NKVHeads, c.HeadDim, 0, false)
	// The index is kept up to date from the first token on, also while attention is still dense.
	b = n.gemm(b, s.in, "indexer.attn_k.weight", s.idxKey, H, sp.KeyDim)
	return b.LayerNorm(s.idxKey, n.weight("indexer.k_norm.weight"), n.weight("indexer.k_norm.bias"), s.idxKey, rows, sp.KeyDim, c.IndexEPS).
		KVStoreBatchedDecode(s.idxKey, s.idxKey, n.idxK, n.idxV, 1, sp.KeyDim, 0, false)
}

func (n *nemoChonkLayer) attention(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
	c, s, sp, rows := n.cfg, n.s, n.cfg.Sparse, n.cfg.rows()
	H, qDim := c.HiddenDim, c.NHeads*c.HeadDim
	b = n.remember(n.gemm(b, s.in, "attn_q.weight", s.q, H, qDim))
	scale := float32(1 / math.Sqrt(float64(c.HeadDim)))
	if c.Select {
		b = b.LayerNorm(s.in, n.weight("indexer.q_norm.weight"), n.weight("indexer.q_norm.bias"), s.idxNormed, rows, H, c.IndexEPS)
		b = n.gemm(b, s.idxNormed, "indexer.attn_q_b.weight", s.idxQuery, H, sp.Heads*sp.KeyDim)
		b = n.gemm(b, s.in, "indexer.proj.weight", s.idxWeights, H, sp.Heads)
		b = b.TokenSelect(s.idxQuery, s.idxWeights, n.idxK, s.scores, s.mask, rows, sp.Heads, sp.KeyDim, sp.TopK, int(c.KVSlots)).
			FlashAttentionMasked(s.q, n.kOff, n.vOff, s.mask, s.attnOut, rows, c.NHeads, c.NKVHeads, c.HeadDim, int(c.KVSlots), scale)
	} else {
		b = b.FlashAttentionBatchedDecodeSplit(s.q, n.kOff, n.vOff, s.attnOut, s.scores, rows, c.NHeads, c.NKVHeads, c.HeadDim, scale, 0, 0)
	}
	b = blocks.AttnMassTap(b, s.q, n.kOff, rows, c.NHeads, c.NKVHeads, c.HeadDim, scale, 0, 0, 0, false, false, 0)
	return n.gemm(b, s.attnOut, "attn_output.weight", s.out, qDim, H)
}

// deltaProduct is the recurrence. Queries, keys and values are packed as one matrix, and so are the decay, the update rates and the output gate.
func (n *nemoChonkLayer) deltaProduct(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
	c, d := n.cfg, n.cfg.Delta()
	raw, ctrl := n.recurrenceInputs()
	b = n.gemm(b, n.s.in, "attn_q.weight", raw, c.HiddenDim, d.MixedDim())
	b = n.gemm(b, n.s.in, "ssm_alpha.weight", ctrl, c.HiddenDim, d.ControlDim())
	return n.gemm(n.recur(b), n.s.delta, "attn_output.weight", n.s.out, d.Heads*gprogram.DELTA_PRODUCT_VALUE, c.HiddenDim)
}

// recurrenceInputs is where the projections in front of the recurrence go.
func (n *nemoChonkLayer) recurrenceInputs() (raw, ctrl uint64) {
	if !n.cfg.Keep {
		return n.s.mixRaw, n.s.ctrl
	}
	raw = n.s.kept + intconv.To[uint64](n.index)*n.cfg.keptFloats()
	return raw, raw + intconv.To[uint64](n.cfg.rows()*n.cfg.Delta().MixedDim())
}

// recur advances the state of the layer by the projected rows.
func (n *nemoChonkLayer) recur(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
	c, s, d := n.cfg, n.s, n.cfg.Delta()
	raw, ctrl := n.recurrenceInputs()
	d.Mixed, d.Control, d.State, d.Eps = s.mixed, ctrl, c.DeltaStateOffsets[n.index], n.layout.RMSNormEPS
	d.DecayBias, d.DecayScale, d.Norm = n.weight("ssm_dt.bias"), n.weight("ssm_a.weight"), n.weight("ssm_norm.weight")
	return b.CausalConv1DSiLU(raw, n.weight("ssm_conv1d.weight"), c.DeltaHistOffset[n.index], s.mixed, c.rows(), d.MixedDim(), c.ConvKernel, c.RowsPerSeq).
		DeltaProduct(s.delta, c.BatchB, c.RowsPerSeq, d)
}

// experts routes by s.shortcut; the shared expert reads s.in like a dense feed-forward block.
func (n *nemoChonkLayer) experts(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
	c, s, rows, format := n.cfg, n.s, n.cfg.rows(), n.cfg.Experts[n.index]
	H, L := c.HiddenDim, c.LatentDim
	b = n.gemm(b, s.shortcut, "ffn_latent_down.weight", s.latent, H, L)
	b = b.MoERouteFromHiddenBias(s.shortcut, n.weight("ffn_gate_inp.weight"), n.weight("exp_probs_b.bias"), s.moeLogits, s.moeScratch, rows, c.NumExperts, H, c.TopK, gprogram.MOE_ROUTE_RENORM, c.RouterScale, n.index).
		MoEUp(s.latent, s.expertAct, s.moeScratch, rows, L, c.ExpertInter, c.TopK, n.index, c.NumExperts, format.GateUp, c.Activation).
		MoEDown(s.expertAct, s.expertOut, s.moeScratch, rows, c.ExpertInter, L, c.TopK, format.MatBytes, n.index, c.NumExperts, format.Down).
		Scale(s.latent, s.routed, rows*L, 0). // the combine step adds to a residual, and there is none. What s.routed holds may not be finite: 0 times it is not 0
		MoECombine(s.expertOut, 0, s.routed, s.routed, s.moeScratch, rows, L, c.TopK, false).
		RMSNormGrouped(s.routed, n.weight("ffn_routed_norm.weight"), s.routed, rows, 1, L, n.layout.RMSNormEPS, 1)
	b = n.gemm(b, s.routed, "ffn_latent_up.weight", s.out, L, H)
	b = n.unit(b, "ffn_up_shexp.weight", "ffn_down_shexp.weight", c.SharedInter, s.shared)
	return b.ElementwiseAdd(s.out, s.shared, s.out, rows*H)
}

// NemoChonkStack is the NemoChonk stack: token embeddings in s.HiddenIn to the LM head's input in s.HiddenIn. A stack cut short (numLayers below the
// number of layouts) ends with one more layer that only leaves in s.HiddenIn what the next mixer would read.
func NemoChonkStack(cfg NemoChonkConfig, s NemoChonkScratch, numLayers int, layouts []gkvcache.TransformerWeightsLayout, residentLayers []backend.DevicePtr, layerLogicalOffsets []uint64) Stack {
	cut := numLayers
	if cut < len(layouts) {
		numLayers++
	}
	pre := func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
		// Every stream starts as the embedding: the gated add of a zero logit adds it once, as in Qwen4Stack.
		rows, H := cfg.rows(), cfg.HiddenDim
		b = b.Scale(s.HiddenIn, s.out, rows*cfg.Streams, 0)
		for st := range cfg.Streams {
			b = b.Scale(s.HiddenIn, s.streams+intconv.To[uint64](st*rows*H), rows*H, 0)
		}
		b = b.SigmoidGatedAdd(s.HiddenIn, s.out, s.streams, rows, cfg.Streams, H, 2)
		return b
	}
	return Stack{NumLayers: numLayers, Pre: pre, Layer: func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder {
		n := newNemoChonkLayer(cfg, s, layouts[l], LayerBase(residentLayers, layerLogicalOffsets, l), l)
		if l == cut {
			return n.read(b, "hc_attn_read.weight", "attn_norm.weight", s.HiddenIn)
		}
		b = n.read(b, "hc_attn_read.weight", "attn_norm.weight", s.in)
		if cfg.IsMoE[l] {
			b = n.read(b, "hc_moe_read.weight", "ffn_pre_exp_norm.weight", s.shortcut)
		}
		if cfg.IsLinear[l] {
			b = n.deltaProduct(b)
		} else {
			b = n.attention(b)
		}
		b = n.write(b, "hc_attn")
		if cfg.LayerHasFFN[l] {
			b = n.read(b, "hc_ffn_read.weight", "ffn_norm.weight", s.in)
			if cfg.IsMoE[l] {
				b = n.experts(b)
			} else {
				b = n.unit(b, "ffn_up.weight", "ffn_down.weight", cfg.DenseInter, s.out)
			}
			b = n.write(b, "hc_ffn")
		}
		if l == len(layouts)-1 {
			b = n.read(b, "hc_head_read.weight", "output_norm.weight", s.HiddenIn)
		}
		return b
	}}
}
