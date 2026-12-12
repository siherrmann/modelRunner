// Package graphs: Inkling 2 (thinkingmachines/Inkling-2-*, GGUF "inkling2" / "inkling2_loop").
//
// A port of llama.cpp's src/models/inkling2.cpp and inkling2-loop.cpp onto gpuer's program ops. Per layer visit:
//
//	attention inputs  = depth mix of the earlier block outputs and the residual stream (1 query on SWA layers, one per
//	                    Q/K/V on full-attention layers), plus the cross-pass controller in looped passes after the first
//	Q, K, V, R        = projections; K and V pass a causal short convolution (with input-dependent per-head taps on
//	                    the full-attention layers); Q, K, R are L2-clipped (Q and R scaled per channel first), V is
//	                    RMS-normalized without a gamma; Q and R carry the log-scaled position factor on full layers
//	attention         = softmax(scale <q, k> + <r, table[d]>) with a per-query sink logit, no RoPE
//	output            = sigmoid(gate) * attention -> Wo -> short convolution
//	residual          = every BlockSize-th layer starts a new stream (the old one joins the block bank)
//	FFN               = depth mix -> (controller) -> norm -> 128-expert top-8 sigmoid MoE with SiTU -> short convolution
//
// Every layer visit (looped layers run several times) owns its KV region and its convolution histories; the weights
// are shared by the visits of one physical layer.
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

// InklingConfig carries the Inkling 2 architecture facts the per-layer layouts do not.
type InklingConfig struct {
	HiddenDim, NHeads, NKVHeads, HeadDim int
	NumLayers                            int
	RMSNormEPS                           float32
	Window                               int // sliding window of the SWA layers
	BlockSize, ConvKernel                int
	RelLength, RelExtent                 int
	QKClip, RelClip                      float32
	LogFloor, LogAlpha                   float32
	Loop                                 bool
	LoopStart, LoopEnd, LoopPass         int
	GateRank                             int

	NumExperts, TopK, ExpertInter int
	RouterScale                   float32
	SituBeta, SituLinBeta         float32
	ExpertMatBytes                uint32

	FallbackQuant gprogram.VMQuantType
	BatchB        int // sequences of the dispatch
	PoolBatch     int // sequences the conv-history pools are laid out for (>= BatchB; 0 = BatchB)
	RowsPerSeq    int // rows (positions) per sequence
	KVSlots       KVSlots
}

// InklingVisit is one layer application: the physical layer whose weights run, and the slot owning its KV / history.
type InklingVisit struct {
	Phys, Slot int
	Pass       int // loop pass (0 outside the loop core)
	InCore     bool
}

// Visits lists the layer applications in execution order; slots follow llama.cpp's cache-slot numbering (physical
// layers first, then the extra passes of the core).
func (c InklingConfig) Visits() []InklingVisit {
	var out []InklingVisit
	if !c.Loop {
		for l := 0; l < c.NumLayers; l++ {
			out = append(out, InklingVisit{Phys: l, Slot: l})
		}
		return out
	}
	for l := 0; l < c.LoopStart; l++ {
		out = append(out, InklingVisit{Phys: l, Slot: l})
	}
	core := c.LoopEnd - c.LoopStart
	for p := 0; p < c.LoopPass; p++ {
		for l := c.LoopStart; l < c.LoopEnd; l++ {
			slot := l
			if p > 0 {
				slot = c.NumLayers + (p-1)*core + (l - c.LoopStart)
			}
			out = append(out, InklingVisit{Phys: l, Slot: slot, Pass: p, InCore: true})
		}
	}
	for l := c.LoopEnd; l < c.NumLayers; l++ {
		out = append(out, InklingVisit{Phys: l, Slot: l})
	}
	return out
}

// NumSlots is the number of KV / history slots (one per layer visit).
func (c InklingConfig) NumSlots() int { return len(c.Visits()) }

// SlotPhys maps every slot to its physical layer.
func (c InklingConfig) SlotPhys() []int {
	out := make([]int, c.NumSlots())
	for _, v := range c.Visits() {
		out[v.Slot] = v.Phys
	}
	return out
}

// InklingKVLayout lays out one KV region per slot; the SWA slots keep a ring of the window.
func InklingKVLayout(c InklingConfig, batch int, isSWA []bool) kvlayout.Layout {
	phys := c.SlotPhys()
	spec := kvSpec(c.KVSlots, batch, len(phys), c.NKVHeads, c.HeadDim)
	spec.WindowFor = func(slot int) int {
		if p := phys[slot]; p < len(isSWA) && isSWA[p] {
			return c.Window
		}
		return 0
	}
	return kvlayout.Build(spec)
}

// InklingConvLayout places the convolution histories: per slot four sites (K, V, attention output, FFN output), each
// [batch][channels][K-1]. The K and V sites (KV width) live in the state pool (PlannedBuffers.DeltaNetState), the two
// output sites (hidden width) in the history pool (DeltaNetConvHistory), so each pool has one per-sequence stride
// (InklingConvRowFloats) and a dispatch over rows lo.. shifts each pool base by lo rows. It returns the float offset
// of site s of slot j (in its pool) at [j][s] and the totals of the state and history pools.
func InklingConvLayout(c InklingConfig, batch int) (offs [][4]uint64, stateTotal, histTotal uint64) {
	if batch < 1 {
		batch = 1
	}
	kvRow, hRow := InklingConvRowFloats(c)
	offs = make([][4]uint64, c.NumSlots())
	for j := range offs {
		offs[j][0] = stateTotal
		stateTotal += uint64(batch) * kvRow
		offs[j][1] = stateTotal
		stateTotal += uint64(batch) * kvRow
		offs[j][2] = histTotal
		histTotal += uint64(batch) * hRow
		offs[j][3] = histTotal
		histTotal += uint64(batch) * hRow
	}
	return offs, stateTotal, histTotal
}

// InklingConvRowFloats is the per-sequence stride of the state pool (KV-width sites) and of the history pool
// (hidden-width sites) of InklingConvLayout.
func InklingConvRowFloats(c InklingConfig) (stateRow, histRow uint64) {
	hs := uint64(max(c.ConvKernel-1, 0))
	return uint64(c.NKVHeads*c.HeadDim) * hs, uint64(c.HiddenDim) * hs
}

// InklingScratch is the activation layout of one Inkling dispatch of Rows rows (float offsets).
type InklingScratch struct {
	Rows                                     int
	Hidden                                   uint64 // residual stream (mem.HiddenIn)
	Bank, MsgBank, Prelude, Msg              uint64
	In, Norm                                 uint64 // [3][rows*H] attention inputs / normalized inputs
	Prep, Down, Gain, Forget                 uint64
	Q, KRaw, VRaw, K, V, R, Sinks, Gate      uint64
	DynK, DynV, AttnOut, Partials, WoOut, Ao uint64
	FfnIn, FfnNorm, MoEOut, FfnOut, Zero     uint64
	MaxBank                                  int
	TotalFloats                              uint64
}

// CreateInklingScratch lays the Inkling scratch out after the regions of mem (which must carry the MoE regions for
// rows, see gengine.ActivationMemoryPlan.WithMoE).
func CreateInklingScratch(c InklingConfig, mem gengine.ActivationMemoryPlan, rows int) InklingScratch {
	if rows < 1 {
		rows = 1
	}
	rh := uint64(rows * c.HiddenDim)
	s := InklingScratch{Rows: rows, Hidden: mem.HiddenIn}
	s.MaxBank = (c.NumLayers + c.BlockSize - 1) / max(c.BlockSize, 1)
	cur := uint64(mem.TotalAllocFloats)
	take := func(n uint64) uint64 {
		off := (cur + 63) &^ 63
		cur = off + n
		return off
	}
	qd := uint64(rows * c.NHeads * c.HeadDim)
	kd := uint64(rows * c.NKVHeads * c.HeadDim)
	s.Bank = take(uint64(s.MaxBank) * rh)
	s.MsgBank = take(uint64(s.MaxBank+1) * rh)
	s.Prelude = take(rh)
	s.Msg = take(4 * rh)
	s.In = take(3 * rh)
	s.Norm = take(3 * rh)
	s.Prep = take(2 * rh)
	s.Down = take(uint64(rows * max(c.GateRank, 1)))
	s.Gain = take(rh)
	s.Forget = take(rh)
	s.Q = take(qd)
	s.KRaw = take(kd)
	s.VRaw = take(kd)
	s.K = take(kd)
	s.V = take(kd)
	s.R = take(uint64(rows * c.NHeads * c.RelLength))
	s.Sinks = take(uint64(rows * c.NHeads))
	s.Gate = take(qd)
	s.DynK = take(uint64(rows * c.NKVHeads * c.ConvKernel))
	s.DynV = take(uint64(rows * c.NKVHeads * c.ConvKernel))
	s.AttnOut = take(qd)
	s.Partials = take(uint64(rows * c.NHeads * 16 * (c.HeadDim + 2)))
	s.WoOut = take(rh)
	s.Ao = take(rh)
	s.FfnIn = take(rh)
	s.FfnNorm = take(rh)
	s.MoEOut = take(rh)
	s.FfnOut = take(rh)
	s.Zero = take(rh)
	s.TotalFloats = cur
	return s
}

// inklingGEMM emits one projection: GEMV for a single row, GEMM otherwise.
func inklingGEMM(b *gprogram.ProgramBuilder, in, w, out uint64, rows, k, n int, q gprogram.VMQuantType) *gprogram.ProgramBuilder {
	if rows <= 1 {
		return b.QuantizedGEMV(in, w, out, k, n, q)
	}
	return b.QuantizedGEMM(in, w, out, rows, k, n, q)
}

// inklingLayerWeights resolves the weight offsets of one physical layer.
type inklingLayerWeights struct {
	base   uint64
	layout gkvcache.TransformerWeightsLayout
	fb     gprogram.VMQuantType
}

func (w inklingLayerWeights) off(role string) uint64 {
	o := w.layout.ExtraOffset(role)
	if o < 0 {
		return 0
	}
	return w.base + uint64(o)
}

func (w inklingLayerWeights) has(role string) bool { return w.layout.ExtraOffset(role) >= 0 }

func (w inklingLayerWeights) quant(role string) gprogram.VMQuantType {
	return blocks.ToVMQuant(w.layout.Extra[role].Quant, w.fb)
}

// inklingBuilder emits the program of one dispatch.
type inklingBuilder struct {
	c       InklingConfig
	s       InklingScratch
	mem     gengine.ActivationMemoryPlan
	kvl     kvlayout.Layout
	conv    [][4]uint64
	weights func(l int) inklingLayerWeights
	isSWA   []bool
	rows    int
	rh      uint64
	nBank   int // block states in the bank
	err     error
}

func (ib *inklingBuilder) copyRows(b *gprogram.ProgramBuilder, src, dst uint64) *gprogram.ProgramBuilder {
	if src == dst {
		return b
	}
	return b.Scale(src, dst, int(ib.rh), 1)
}

// control applies the cross-pass controller c (0..3 = q, k, v, ffn) to x with message m: out = x - tanh(f)*x + tanh(g)*m,
// [g; f] = W_{gain,forget} W_down [x/rms(x), m/rms(m)].
func (ib *inklingBuilder) control(b *gprogram.ProgramBuilder, w inklingLayerWeights, ctrl string, x, m, out uint64) *gprogram.ProgramBuilder {
	c, s, H := ib.c, ib.s, ib.c.HiddenDim
	b = b.InklingLoopPrep(x, m, s.Prep, ib.rows, H, 1e-6)
	b = inklingGEMM(b, s.Prep, w.off("loop_"+ctrl+"_ctrl_down"), s.Down, ib.rows, 2*H, c.GateRank, w.quant("loop_"+ctrl+"_ctrl_down"))
	b = inklingGEMM(b, s.Down, w.off("loop_"+ctrl+"_ctrl_gain"), s.Gain, ib.rows, c.GateRank, H, w.quant("loop_"+ctrl+"_ctrl_gain"))
	b = inklingGEMM(b, s.Down, w.off("loop_"+ctrl+"_ctrl_forget"), s.Forget, ib.rows, c.GateRank, H, w.quant("loop_"+ctrl+"_ctrl_forget"))
	return b.InklingLoopMix(x, m, s.Gain, s.Forget, out, int(ib.rh))
}

// layer emits one layer visit. msgs != 0 is the 4-message region of a looped pass after the first.
func (ib *inklingBuilder) layer(b *gprogram.ProgramBuilder, v InklingVisit, ip int, msgs uint64) *gprogram.ProgramBuilder {
	c, s := ib.c, ib.s
	H, nH, nKV, hd := c.HiddenDim, c.NHeads, c.NKVHeads, c.HeadDim
	rows, rh := ib.rows, ib.rh
	w := ib.weights(v.Phys)
	lay := w.layout
	swa := v.Phys < len(ib.isSWA) && ib.isSWA[v.Phys]
	eps := lay.RMSNormEPS
	k := c.ConvKernel
	rps := max(c.RowsPerSeq, 1)
	hist := ib.conv[v.Slot]
	kvDim := nKV * hd
	msg := func(j int) uint64 { return msgs + uint64(j)*rh }

	// Attention inputs: the depth mix (one query on SWA layers, Q/K/V queries on full layers) or the stream itself.
	var inputs [3]uint64
	if w.has("attn_res_query") {
		nq := 3
		if swa {
			nq = 1
		}
		b = b.InklingDepthMix(s.Bank, s.Hidden, w.off("attn_res_query"), s.In, rows, H, ib.nBank, nq, rh, rh, 1e-6)
		for j := range inputs {
			if swa {
				inputs[j] = s.In
			} else {
				inputs[j] = s.In + uint64(j)*rh
			}
		}
	} else {
		inputs = [3]uint64{s.Hidden, s.Hidden, s.Hidden}
	}
	if msgs != 0 {
		if inputs[1] == inputs[0] {
			// one mixed input (SWA layer): each controller needs its own copy of it
			for j := 1; j < 3; j++ {
				b = ib.copyRows(b, inputs[0], s.In+uint64(j)*rh)
				inputs[j] = s.In + uint64(j)*rh
			}
		}
		for j, ctrl := range []string{"q", "k", "v"} {
			b = ib.control(b, w, ctrl, inputs[j], msg(j), s.In+uint64(j)*rh)
			inputs[j] = s.In + uint64(j)*rh
		}
	}
	var normed [3]uint64
	switch {
	case swa && msgs != 0:
		for j := range normed {
			normed[j] = s.Norm + uint64(j)*rh
			b = b.RMSNormBatched(inputs[j], w.off("attn_norm"), normed[j], H, eps, 1, rows)
		}
	case swa:
		normed[0] = s.Norm
		b = b.RMSNormBatched(inputs[0], w.off("attn_norm"), normed[0], H, eps, 1, rows)
		normed[1], normed[2] = normed[0], normed[0]
	default:
		for j, role := range []string{"attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"} {
			normed[j] = s.Norm + uint64(j)*rh
			b = b.RMSNormBatched(inputs[j], w.off(role), normed[j], H, eps, 1, rows)
		}
	}

	// Projections.
	b = inklingGEMM(b, normed[0], w.off("attn_q"), s.Q, rows, H, nH*hd, w.quant("attn_q"))
	b = inklingGEMM(b, normed[0], w.off("attn_rel"), s.R, rows, H, nH*c.RelLength, w.quant("attn_rel"))
	b = inklingGEMM(b, normed[0], w.off("attn_sink_proj"), s.Sinks, rows, H, nH, w.quant("attn_sink_proj"))
	b = inklingGEMM(b, normed[0], w.off("attn_gate"), s.Gate, rows, H, nH*hd, w.quant("attn_gate"))
	b = inklingGEMM(b, normed[1], w.off("attn_k"), s.KRaw, rows, H, kvDim, w.quant("attn_k"))
	b = inklingGEMM(b, normed[2], w.off("attn_v"), s.VRaw, rows, H, kvDim, w.quant("attn_v"))
	dynHeads := 0
	convScale := float32(1 / math.Sqrt(float64(k+1)))
	if !swa {
		dynHeads = nKV
		convScale = float32(1 / math.Sqrt(float64(2*k+1)))
		b = inklingGEMM(b, normed[1], w.off("attn_k_conv_proj"), s.DynK, rows, H, nKV*k, w.quant("attn_k_conv_proj"))
		b = inklingGEMM(b, normed[2], w.off("attn_v_conv_proj"), s.DynV, rows, H, nKV*k, w.quant("attn_v_conv_proj"))
	}
	b = b.InklingShortConvState(s.KRaw, w.off("attn_k_conv"), hist[0], s.K, s.DynK, rows, kvDim, k, rps, dynHeads, convScale)
	b = b.InklingShortConvState(s.VRaw, w.off("attn_v_conv"), hist[1], s.V, s.DynV, rows, kvDim, k, rps, dynHeads, convScale)

	// Clips, gamma-less V norm, position factor of the full layers.
	tau := uint32(0)
	if !swa {
		tau = gprogram.INKLING_CLIP_TAU
	}
	b = b.InklingRowClip(s.Q, s.Q, w.off("attn_q_clip"), rows*nH, hd, nH, gprogram.INKLING_CLIP_SCALE|tau, c.QKClip, c.LogAlpha, c.LogFloor)
	b = b.InklingRowClip(s.K, s.K, 0, rows*nKV, hd, nKV, 0, c.QKClip, 0, 1)
	b = b.InklingRowClip(s.V, s.V, 0, rows*nKV, hd, nKV, gprogram.INKLING_CLIP_RMS, eps, 0, 1)
	b = b.InklingRowClip(s.R, s.R, w.off("attn_rel_clip"), rows*nH, c.RelLength, nH, gprogram.INKLING_CLIP_SCALE|tau, c.RelClip, c.LogAlpha, c.LogFloor)

	// KV store and attention with the relative-position bias and the per-query sinks.
	ring := ib.kvl.RingOf(v.Slot)
	window, extent := 0, c.RelExtent
	if swa {
		window, extent = c.Window, c.Window
	}
	storeWindow, circular := window, ring > 0
	if circular {
		storeWindow = ring
	}
	kOff, vOff := ib.kvl.KOffset(v.Slot), ib.kvl.VOffset(v.Slot)
	b = blocks.RotateForQuantizedKV(b, s.Q, rows, nH, hd)
	b = blocks.RotateForQuantizedKV(b, s.K, rows, nKV, hd)
	b = blocks.RotateForQuantizedKV(b, s.V, rows, nKV, hd)
	b = b.KVStoreBatchedDecode(s.K, s.V, kOff, vOff, nKV, hd, storeWindow, circular)
	b = b.FlashAttentionRelBias(s.Q, kOff, vOff, s.AttnOut, s.Partials, rows, nH, nKV, hd, float32(1/math.Sqrt(float64(hd))), window, ring,
		s.R, s.Sinks, w.off("attn_rel_bias"), c.RelLength, extent)
	b = blocks.RotateForQuantizedKV(b, s.AttnOut, rows, nH, hd)
	b = b.Sigmoid(s.Gate, s.Gate, rows*nH*hd)
	b = b.ElementwiseMul(s.AttnOut, s.Gate, s.AttnOut, rows*nH*hd)
	b = inklingGEMM(b, s.AttnOut, w.off("attn_output"), s.WoOut, rows, nH*hd, H, w.quant("attn_output"))
	b = b.InklingShortConv(s.WoOut, w.off("attn_post_conv"), hist[2], s.Ao, 0, rows, H, k, rps, 0, float32(1/math.Sqrt(float64(k+1))))

	// Residual: a block start moves the stream into the bank and restarts it from the attention output.
	if ip%c.BlockSize == 0 {
		if ib.nBank >= s.MaxBank {
			ib.err = fmt.Errorf("inkling2: block bank overflow at layer %d (%d states)", ip, ib.nBank)
			return b
		}
		b = ib.copyRows(b, s.Hidden, s.Bank+uint64(ib.nBank)*rh)
		ib.nBank++
		b = ib.copyRows(b, s.Ao, s.Hidden)
	} else {
		b = b.ResidualAdd(s.Hidden, s.Ao, s.Hidden, int(rh), 1)
	}

	// FFN: depth mix, controller, norm, routed experts, short convolution, residual.
	b = b.InklingDepthMix(s.Bank, s.Hidden, w.off("ffn_res_query"), s.FfnIn, rows, H, ib.nBank, 1, rh, rh, 1e-6)
	ffnIn := s.FfnIn
	if msgs != 0 {
		b = ib.control(b, w, "ffn", s.FfnIn, msg(3), s.In)
		ffnIn = s.In
	}
	b = b.RMSNormBatched(ffnIn, w.off("ffn_norm"), s.FfnNorm, H, eps, 1, rows)
	flags := gprogram.MOE_ROUTE_RENORM
	if w.has("exp_probs_b") {
		b = b.MoERouteFromHiddenBias(s.FfnNorm, w.off("ffn_gate_inp"), w.off("exp_probs_b"), ib.mem.MoELogits, ib.mem.MoEScratch, rows, c.NumExperts, H, c.TopK, flags, c.RouterScale, v.Phys)
	} else {
		b = b.MoERouteFromHidden(s.FfnNorm, w.off("ffn_gate_inp"), ib.mem.MoELogits, ib.mem.MoEScratch, rows, c.NumExperts, H, c.TopK, flags|gprogram.MOE_ROUTE_SIGMOID, c.RouterScale, v.Phys)
	}
	b = b.MoEGateUpSiTU(s.FfnNorm, ib.mem.MoEAct, ib.mem.MoEScratch, rows, H, c.ExpertInter, c.TopK, c.ExpertMatBytes, v.Phys, c.NumExperts, gprogram.QUANT_Q_4_1, c.SituBeta, c.SituLinBeta)
	b = b.MoEDown(ib.mem.MoEAct, ib.mem.MoEY, ib.mem.MoEScratch, rows, c.ExpertInter, H, c.TopK, c.ExpertMatBytes, v.Phys, c.NumExperts, gprogram.QUANT_Q_4_1)
	b = b.MoECombine(ib.mem.MoEY, 0, s.Zero, s.MoEOut, ib.mem.MoEScratch, rows, H, c.TopK, false)
	b = b.InklingShortConv(s.MoEOut, w.off("ffn_post_conv"), hist[3], s.FfnOut, 0, rows, H, k, rps, 0, float32(1/math.Sqrt(float64(k+1))))
	return b.ResidualAdd(s.Hidden, s.FfnOut, s.Hidden, int(rh), 1)
}

// BuildInklingBatchedKernel emits the whole Inkling forward of one dispatch into b: the token-embedding norm, every
// layer visit, the output depth mix (leaving the stream in mem.HiddenIn for the final norm and the LM head).
// layouts/residentLayers/layerLogicalOffsets locate the per-layer blobs (layer 0 also carries token_embd_norm and
// output_res_query).
// inklingStack is the forward pass as pieces: the prologue, one function per layer VISIT in execution order, and
// the epilogue, plus the physical layer each visit reads. The pieces share one builder state (the block bank and
// the loop's message bank move across visits), so they must be run once each, in order.
// BuildInklingBatchedKernel runs them into one program; BuildInklingLayeredKernel gives each visit its own, which
// is what a streamed model needs -- a piece per staging of the weights.
func inklingStack(
	mem gengine.ActivationMemoryPlan,
	c InklingConfig,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
) (pre, tail func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder, steps []func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder, layerOf []int, errp *error, err error) {
	rows := max(c.BatchB, 1) * max(c.RowsPerSeq, 1)
	if c.BlockSize < 1 || c.ConvKernel < 2 || c.RelLength < 1 || c.NumExperts < 1 || c.GateRank < 0 {
		return nil, nil, nil, nil, nil, fmt.Errorf("inkling2: incomplete architecture config %+v", c)
	}
	if len(layouts) < c.NumLayers {
		return nil, nil, nil, nil, nil, fmt.Errorf("inkling2: %d layer layouts for %d layers", len(layouts), c.NumLayers)
	}
	isSWA := make([]bool, c.NumLayers)
	for l := range isSWA {
		isSWA[l] = layouts[l].IsSWA
	}
	conv, _, _ := InklingConvLayout(c, max(c.PoolBatch, c.BatchB))
	ib := &inklingBuilder{
		c: c, s: CreateInklingScratch(c, mem, rows), mem: mem, kvl: InklingKVLayout(c, c.BatchB, isSWA), conv: conv, isSWA: isSWA,
		rows: rows, rh: uint64(rows * c.HiddenDim),
		weights: func(l int) inklingLayerWeights {
			return inklingLayerWeights{base: LayerBase(residentLayers, layerLogicalOffsets, l), layout: layouts[l], fb: c.FallbackQuant}
		},
	}
	s := ib.s
	w0 := ib.weights(0)

	pre = func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
		// the MoE combine adds onto a zero row block: derive it from the (finite) embedded input every dispatch, so no host
		// zeroing has to track which shape last used the pool
		b = b.Scale(s.Hidden, s.Zero, int(ib.rh), 0)
		if w0.has("token_embd_norm") {
			b = b.RMSNormBatched(s.Hidden, w0.off("token_embd_norm"), s.FfnIn, c.HiddenDim, 1e-6, 1, rows)
			b = ib.copyRows(b, s.FfnIn, s.Hidden)
		}
		return b
	}
	tail = func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
		if w0.has("output_res_query") {
			b = b.InklingDepthMix(s.Bank, s.Hidden, w0.off("output_res_query"), s.FfnIn, rows, c.HiddenDim, ib.nBank, 1, ib.rh, ib.rh, 1e-6)
			b = ib.copyRows(b, s.FfnIn, s.Hidden)
		}
		return b
	}

	preludeBank := -1
	passBank := 0
	for _, v := range c.Visits() {
		v := v
		layerOf = append(layerOf, v.Phys)
		steps = append(steps, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			msgs := uint64(0)
			if v.InCore && v.Phys == c.LoopStart {
				if v.Pass == 0 {
					// every pass starts from the prelude output and the prelude's bank
					b = ib.copyRows(b, s.Hidden, s.Prelude)
					preludeBank = ib.nBank
				} else {
					// the previous pass's bank after its first core block, then its output, are the message states
					nMsg := ib.nBank - (preludeBank + 1)
					for j := 0; j < nMsg; j++ {
						b = ib.copyRows(b, s.Bank+uint64(preludeBank+1+j)*ib.rh, s.MsgBank+uint64(j)*ib.rh)
					}
					b = ib.copyRows(b, s.Hidden, s.MsgBank+uint64(nMsg)*ib.rh)
					passBank = nMsg
					b = ib.copyRows(b, s.Prelude, s.Hidden)
					ib.nBank = preludeBank
				}
			}
			if v.InCore && v.Pass > 0 {
				lw := ib.weights(v.Phys)
				if !lw.has("loop_msg_query") {
					ib.err = fmt.Errorf("inkling2: looped layer %d has no loop_msg_query", v.Phys)
					return b
				}
				b = b.InklingDepthMix(s.MsgBank, s.MsgBank+uint64(passBank)*ib.rh, lw.off("loop_msg_query"), s.Msg, rows, c.HiddenDim, passBank, 4, ib.rh, ib.rh, 1e-6)
				msgs = s.Msg
			}
			return ib.layer(b, v, v.Phys, msgs)
		})
	}
	return pre, tail, steps, layerOf, &ib.err, nil
}

// BuildInklingBatchedKernel builds the whole Inkling 2 forward pass into one program.
func BuildInklingBatchedKernel(
	b *gprogram.ProgramBuilder,
	mem gengine.ActivationMemoryPlan,
	c InklingConfig,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
) (*gprogram.ProgramBuilder, error) {
	pre, tail, steps, _, errp, err := inklingStack(mem, c, layouts, residentLayers, layerLogicalOffsets)
	if err != nil {
		return b, err
	}
	b = pre(b)
	// LayerLimit stops the forward after the first N layer visits, the same way the other batched builders honour
	// it. With it the program is a prefix of the real one, which is what lets a bisect find the first visit whose
	// activations diverge from another backend's.
	if n := layersToBuild(len(steps)); n < len(steps) {
		steps = steps[:n]
	}
	for _, step := range steps {
		b = step(b)
		if *errp != nil {
			return b, *errp
		}
	}
	return tail(b), nil
}

// BuildInklingLayeredKernel builds one program per layer visit: what a streamed model (RunnerOptions.GPULimitMB)
// replays, staging the weights of each visit's own physical layer. LayerOf names that layer, since a looped layer
// is visited once per pass and so several programs read the same weights.
func BuildInklingLayeredKernel(
	mem gengine.ActivationMemoryPlan,
	c InklingConfig,
	layouts []gkvcache.TransformerWeightsLayout,
	residentLayers []backend.DevicePtr,
	layerLogicalOffsets []uint64,
) (gengine.LayeredPrograms, error) {
	pre, tail, steps, layerOf, errp, err := inklingStack(mem, c, layouts, residentLayers, layerLogicalOffsets)
	if err != nil {
		return gengine.LayeredPrograms{}, err
	}
	lp, err := BuildLayered(len(steps), pre, func(b *gprogram.ProgramBuilder, i int) *gprogram.ProgramBuilder {
		return steps[i](b)
	}, tail)
	if err != nil {
		return lp, err
	}
	if *errp != nil {
		return lp, *errp
	}
	lp.LayerOf = layerOf[:len(lp.Layers)]
	return lp, nil
}
