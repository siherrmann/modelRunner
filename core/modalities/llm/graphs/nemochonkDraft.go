package graphs

import (
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// The draft head of NemoChonk (multi-token prediction) is one more attention layer with routed experts behind the trunk, but on a plain residual.
// Its input at a position joins the trunk's output there with the embedding of the token that came next; its output predicts the token after that
// one, and is what the head takes for the trunk's output when it goes on by itself.

// NemoChonkDraftScratch holds the activation-pool float offsets of a draft-head program. NemoChonkScratch.HiddenIn is the trunk's output on entry.
type NemoChonkDraftScratch struct {
	NemoChonkScratch
	Next uint64 // [rows, H]: the embeddings of the next tokens on entry

	normed, joined, residual uint64
}

// CreateNemoChonkDraftScratch lays out the scratch of cfg's dispatch shape; remember is the program that only fills the K/V.
func CreateNemoChonkDraftScratch(cfg NemoChonkConfig, remember bool) NemoChonkDraftScratch {
	var s NemoChonkDraftScratch
	var cur uint64
	take, H, sp := cfg.taker(&cur), cfg.HiddenDim, cfg.Sparse
	s.HiddenIn, s.Next, s.normed, s.joined, s.in = take(H), take(H), take(H), take(2*H), take(H)
	if remember {
		s.k, s.v, s.idxKey = take(cfg.NKVHeads*cfg.HeadDim), take(cfg.NKVHeads*cfg.HeadDim), take(sp.KeyDim)
		s.TotalFloats = cur
		return s
	}
	s.residual, s.shortcut, s.out = take(H), take(H), take(H)
	s.blocks(cfg, cur)
	return s
}

// NemoChonkDraft emits the draft head, whose layer has the given index, layout and weight base. It leaves its output in s.HiddenIn. The program with
// remember stops at the K/V and keeps s.HiddenIn.
func NemoChonkDraft(b *gprogram.ProgramBuilder, cfg NemoChonkConfig, s NemoChonkDraftScratch, layout gkvcache.TransformerWeightsLayout, base uint64, index int, remember bool) *gprogram.ProgramBuilder {
	n := newNemoChonkLayer(cfg, s.NemoChonkScratch, layout, base, index)
	rows, H := cfg.rows(), cfg.HiddenDim
	norm := func(in uint64, weight string, out uint64) {
		b = b.RMSNormGrouped(in, n.weight(weight), out, rows, 1, H, layout.RMSNormEPS, 1)
	}
	norm(s.Next, "nextn.enorm.weight", s.Next)
	norm(s.HiddenIn, "nextn.hnorm.weight", s.normed)
	b = b.ConcatDualEmb(s.Next, s.normed, s.joined, rows, H, H)
	x := s.normed // no longer needed
	b = n.gemm(b, s.joined, "nextn.eh_proj.weight", x, 2*H, H)
	norm(x, "attn_norm.weight", s.in)
	if remember {
		return n.remember(b)
	}
	b = n.attention(b).ElementwiseAdd(x, s.out, s.residual, rows*H)
	norm(s.residual, "ffn_norm.weight", s.in)
	norm(x, "ffn_pre_exp_norm.weight", s.shortcut)
	b = n.experts(b).ElementwiseAdd(s.residual, s.out, s.out, rows*H)
	norm(s.out, "nextn.shared_head_norm.weight", s.HiddenIn)
	return b
}

// NemoChonkRewind advances the recurrent states over the rows of the dispatch that ran last once more, without the layers between them: cfg and s are
// those of that dispatch, with Keep. Run on the states from before it, with a negative position for every row to leave out, it takes back those rows.
func NemoChonkRewind(b *gprogram.ProgramBuilder, cfg NemoChonkConfig, s NemoChonkScratch, layouts []gkvcache.TransformerWeightsLayout, residentLayers []backend.DevicePtr, layerLogicalOffsets []uint64) *gprogram.ProgramBuilder {
	for l, layout := range layouts {
		if layout.IsLinearAttn {
			b = newNemoChonkLayer(cfg, s, layout, LayerBase(residentLayers, layerLogicalOffsets, l), l).recur(b)
		}
	}
	return b
}
