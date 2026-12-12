package llm

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// Layer blobs of the Inkling 2 family (formats.InklingConfig). The projections keep their checkpoint format when the
// GEMM kernels read it (else they are requantized to Q8_0); every small vector and table (norms, clip scales, the
// relative-bias table, the convolution taps, the residual queries, the loop controllers) is stored as fp32. Layer 0
// also carries the two model-level vectors the layer program reads (token_embd_norm, output_res_query).

// inklingAlign is the byte alignment of every tensor in an Inkling layer blob.
const inklingAlign = 256

type inklingStore int

const (
	inklingKeep   inklingStore = iota // native GEMM format, copied as is
	inklingQ8     inklingStore = iota // requantized to Q8_0
	inklingQ4K    inklingStore = iota // requantized to Q4_K (unquantized checkpoint, q4_k weight quant)
	inklingF32    inklingStore = iota // dequantized to fp32
	inklingNoData inklingStore = iota // placeholder of a missing optional tensor
)

// inklingPlacement is one tensor of a layer blob.
type inklingPlacement struct {
	role   string // layout role (Extra key, or one of the standard roles below)
	tensor string // GGUF tensor name
	offset int64
	bytes  int64
	store  inklingStore
	quant  backend.QuantType
}

// inklingRole describes one tensor of an Inkling layer: GGUF suffix, whether it is a GEMM weight and whether it must exist.
type inklingRole struct {
	role, suffix string
	weight       bool
}

var inklingLayerRoles = []inklingRole{
	{"attn_q", "attn_q.weight", true}, {"attn_k", "attn_k.weight", true}, {"attn_v", "attn_v.weight", true},
	{"attn_output", "attn_output.weight", true}, {"attn_gate", "attn_gate.weight", true},
	{"attn_sink_proj", "attn_sink_proj.weight", true}, {"attn_rel", "attn_rel.weight", true},
	{"attn_k_conv_proj", "attn_k_conv_proj.weight", true}, {"attn_v_conv_proj", "attn_v_conv_proj.weight", true},
	{"attn_norm", "attn_norm.weight", false}, {"attn_q_inp_norm", "attn_q_inp_norm.weight", false},
	{"attn_k_inp_norm", "attn_k_inp_norm.weight", false}, {"attn_v_inp_norm", "attn_v_inp_norm.weight", false},
	{"attn_q_clip", "attn_q_clip.weight", false}, {"attn_rel_bias", "attn_rel_bias.weight", false},
	{"attn_rel_clip", "attn_rel_clip.weight", false}, {"attn_k_conv", "attn_k_conv.weight", false},
	{"attn_v_conv", "attn_v_conv.weight", false}, {"attn_post_conv", "attn_post_conv.weight", false},
	{"ffn_post_conv", "ffn_post_conv.weight", false}, {"attn_res_query", "attn_res_query.weight", false},
	{"ffn_res_query", "ffn_res_query.weight", false}, {"ffn_norm", "ffn_norm.weight", false},
	{"ffn_gate_inp", "ffn_gate_inp.weight", false}, {"exp_probs_b", "exp_probs_b.bias", false},
	{"loop_msg_query", "loop_msg_query.weight", false},
}

// inklingLoopControllers are the per-layer controller projections of the looped core (fp32 in the checkpoint).
var inklingLoopControllers = func() []inklingRole {
	var out []inklingRole
	for _, c := range []string{"q", "k", "v", "ffn"} {
		for _, p := range []string{"down", "gain", "forget"} {
			r := "loop_" + c + "_ctrl_" + p
			out = append(out, inklingRole{r, r + ".weight", false})
		}
	}
	return out
}()

// inklingGlobalRoles are the model-level vectors packed into layer 0.
var inklingGlobalRoles = []inklingRole{{"token_embd_norm", "token_embd_norm.weight", false}, {"output_res_query", "output_res_query.weight", false}}

func tensorElems(t formats.TensorInfo) int {
	n := 1
	for _, d := range t.Dims {
		n *= int(d)
	}
	return n
}

// inklingGEMMQuant maps a GGUF type to the backend format the GEMM kernels read natively (ok=false: needs a requant).
func inklingGEMMQuant(ggmlType uint32) (backend.QuantType, bool) {
	switch ggmlType {
	case 0:
		return backend.QUANT_FP_32, true
	case 1:
		return backend.QUANT_FP_16, true
	case 2:
		return backend.QUANT_Q_4_0, true
	case 3:
		return backend.QUANT_Q_4_1, true
	case 8:
		return backend.QUANT_Q_8_0, true
	case 12:
		return backend.QUANT_Q_4_K, true
	case 13:
		return backend.QUANT_Q_5_K, true
	case 14:
		return backend.QUANT_Q_6_K, true
	case 30:
		return backend.QUANT_BF_16, true
	}
	return 0, false
}

// inklingLayerPlan places every tensor of layer blockIdx; the same plan drives the layout and the packing.
func inklingLayerPlan(ex formats.LayerWeightExtractor, blockIdx int, quantType string) ([]inklingPlacement, int64, error) {
	var out []inklingPlacement
	var cur int64
	place := func(r inklingRole, name string) error {
		t, ok := ex.GetTensorInfo(name)
		if !ok {
			return nil
		}
		p := inklingPlacement{role: r.role, tensor: name, offset: cur}
		n := tensorElems(t)
		switch {
		case !r.weight:
			p.store, p.quant, p.bytes = inklingF32, backend.QUANT_FP_32, int64(n)*4
		default:
			if k, requant := q4KRequantPlan(quantType, t, t.Data, true); requant {
				p.store, p.quant, p.bytes = inklingQ4K, backend.QUANT_Q_4_K, formats.Q4_KBytesForElemCount(k)
			} else if q, native := inklingGEMMQuant(t.Type); native {
				p.store, p.quant, p.bytes = inklingKeep, q, int64(len(t.Data))
			} else if n%32 == 0 {
				p.store, p.quant, p.bytes = inklingQ8, backend.QUANT_Q_8_0, formats.Q8_0BytesForElemCount(n)
			} else {
				return fmt.Errorf("layer %d: %s has ggml type %d, which no GEMM kernel reads and which cannot be requantized (%d values)", blockIdx, name, t.Type, n)
			}
		}
		if p.store == inklingKeep && p.bytes == 0 {
			return fmt.Errorf("layer %d: tensor %s has no data", blockIdx, name)
		}
		out = append(out, p)
		cur += (p.bytes + inklingAlign - 1) / inklingAlign * inklingAlign
		return nil
	}
	roles := append(append([]inklingRole(nil), inklingLayerRoles...), inklingLoopControllers...)
	for _, r := range roles {
		if err := place(r, fmt.Sprintf("blk.%d.%s", blockIdx, r.suffix)); err != nil {
			return nil, 0, err
		}
	}
	if blockIdx == 0 {
		for _, r := range inklingGlobalRoles {
			if err := place(r, r.suffix); err != nil {
				return nil, 0, err
			}
		}
	}
	return out, cur, nil
}

// computeInklingLayerLayout is computeLayerLayout for the Inkling 2 family: standard roles where they exist (Q/K/V/O,
// the SWA input norm, the FFN norm, the fp32 router), every other tensor as an Extra role.
func computeInklingLayerLayout(ex formats.LayerWeightExtractor, blockIdx int, cfg formats.ModelConfig, quantType string) (gkvcache.TransformerWeightsLayout, error) {
	plan, total, err := inklingLayerPlan(ex, blockIdx, quantType)
	if err != nil {
		return gkvcache.TransformerWeightsLayout{}, err
	}
	headDim := int(cfg.HeadDim)
	nHeads, nKV := int(cfg.HeadCount), int(cfg.KVHeadCount)
	if blockIdx < len(cfg.LayerHeadCounts) && cfg.LayerHeadCounts[blockIdx] > 0 {
		nHeads = int(cfg.LayerHeadCounts[blockIdx])
	}
	if blockIdx < len(cfg.LayerKVHeadCounts) && cfg.LayerKVHeadCounts[blockIdx] > 0 {
		nKV = int(cfg.LayerKVHeadCounts[blockIdx])
	}
	lay := gkvcache.TransformerWeightsLayout{
		HiddenDim: int(cfg.EmbeddingDim), NumHeads: nHeads, NumKVHeads: nKV, HeadDim: headDim, IntermediateDim: int(cfg.RoutedExpertFF),
		InputRMSNormOffset: -1, WqOffset: -1, WqBiasOffset: -1, WkOffset: -1, WkBiasOffset: -1, WvOffset: -1, WvBiasOffset: -1, WoOffset: -1,
		PostRMSNormOffset: -1, PostAttnRMSNormOffset: -1, FFNRMSNormOffset: -1, PostFFWRMSNormOffset: -1, PostLayerNormOffset: -1, PostNormOffset: -1,
		WgateOffset: -1, WupOffset: -1, WdownOffset: -1, InpGateOffset: -1, ProjOffset: -1, WqNormOffset: -1, WkNormOffset: -1,
		RouterOffset: -1, SinksOffset: -1, SSMConv1DOffset: -1, SSMQKVOffset: -1, SSMGateOffset: -1, SSMAlphaOffset: -1, SSMBetaOffset: -1,
		SSMAOffset: -1, SSMDtBiasOffset: -1, SSMNormOffset: -1, SSMOutOffset: -1,
		TotalBytes: total, LayerOutputScale: 1, RMSNormEPS: cfg.RMSNormEPS, NormType: 1, RefKVLayer: blockIdx, NoRoPE: true,
		IsSWA: blockIdx < len(cfg.LayerIsSWA) && cfg.LayerIsSWA[blockIdx], SlidingWindow: int(cfg.SlidingWindow),
		IsMoE: true, NumExperts: int(cfg.RoutedExperts), ExpertsUsed: int(cfg.RoutedExpertsUsed), RouterQuant: backend.QUANT_FP_32,
		Extra: map[string]gkvcache.ExtraTensor{},
	}
	if lay.RMSNormEPS <= 0 {
		lay.RMSNormEPS = 1e-6
	}
	for _, p := range plan {
		switch p.role {
		case "attn_q":
			lay.WqOffset, lay.WqQuant = p.offset, p.quant
		case "attn_k":
			lay.WkOffset, lay.WkQuant = p.offset, p.quant
		case "attn_v":
			lay.WvOffset, lay.WvQuant = p.offset, p.quant
		case "attn_output":
			lay.WoOffset, lay.WoQuant = p.offset, p.quant
		case "attn_norm":
			lay.InputRMSNormOffset = p.offset
		case "ffn_norm":
			lay.FFNRMSNormOffset = p.offset
		case "ffn_gate_inp":
			lay.RouterOffset = p.offset
		}
		lay.Extra[p.role] = gkvcache.ExtraTensor{Offset: p.offset, Quant: p.quant}
	}
	for _, need := range []string{"attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_sink_proj", "attn_rel", "attn_q_clip",
		"attn_rel_bias", "attn_rel_clip", "attn_k_conv", "attn_v_conv", "attn_post_conv", "ffn_post_conv", "ffn_res_query", "ffn_norm", "ffn_gate_inp"} {
		if _, ok := lay.Extra[need]; !ok {
			return lay, fmt.Errorf("inkling2: layer %d is missing blk.%d.%s", blockIdx, blockIdx, need)
		}
	}
	return lay, nil
}

// packInklingLayerData builds the layer blob of computeInklingLayerLayout.
func packInklingLayerData(ex formats.LayerWeightExtractor, blockIdx int, layout gkvcache.TransformerWeightsLayout, quantType string) ([]byte, error) {
	plan, total, err := inklingLayerPlan(ex, blockIdx, quantType)
	if err != nil {
		return nil, err
	}
	if total != layout.TotalBytes {
		return nil, fmt.Errorf("inkling2: layer %d blob is %d bytes, the layout says %d", blockIdx, total, layout.TotalBytes)
	}
	buf := make([]byte, total)
	for _, p := range plan {
		t, ok := ex.GetTensorInfo(p.tensor)
		if !ok {
			return nil, fmt.Errorf("inkling2: tensor %s vanished", p.tensor)
		}
		dst := buf[p.offset : p.offset+p.bytes]
		switch p.store {
		case inklingKeep:
			copy(dst, t.Data)
		case inklingF32:
			if t.Type == 0 {
				copy(dst, t.Data)
			} else if err := formats.DequantizeTensor(t, dst); err != nil {
				return nil, fmt.Errorf("inkling2: %s: %w", p.tensor, err)
			}
		case inklingQ8, inklingQ4K:
			f32 := make([]byte, tensorElems(t)*4)
			if err := formats.DequantizeTensor(t, f32); err != nil {
				return nil, fmt.Errorf("inkling2: %s: %w", p.tensor, err)
			}
			if p.store == inklingQ8 {
				err = formats.QuantizeF32ToQ8_0Bytes(f32, dst)
			} else {
				err = formats.QuantizeF32ToQ4_KBytes(f32, dst)
			}
			if err != nil {
				return nil, fmt.Errorf("inkling2: requantizing %s: %w", p.tensor, err)
			}
		}
	}
	return buf, nil
}

// inklingF32At reads n fp32 values of an Extra role of a packed layer blob (tests and host-side checks).
func inklingF32At(blob []byte, layout gkvcache.TransformerWeightsLayout, role string, n int) []float32 {
	off := layout.ExtraOffset(role)
	if off < 0 || int(off)+4*n > len(blob) {
		return nil
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(blob[int(off)+4*i:]))
	}
	return out
}

// inklingGraphConfig is the model part of graphs.InklingConfig (the dispatch shape, quant fallback and KV slots are set
// per call by the batched generator).
func inklingGraphConfig(cfg formats.ModelConfig) graphs.InklingConfig {
	ic := cfg.Inkling
	c := graphs.InklingConfig{
		HiddenDim: int(cfg.EmbeddingDim), NHeads: int(cfg.HeadCount), NKVHeads: int(cfg.KVHeadCount), HeadDim: int(cfg.HeadDim),
		NumLayers: int(cfg.BlockCount), RMSNormEPS: cfg.RMSNormEPS, Window: int(cfg.SlidingWindow),
		NumExperts: int(cfg.RoutedExperts), TopK: int(cfg.RoutedExpertsUsed), ExpertInter: int(cfg.RoutedExpertFF), RouterScale: cfg.RouterScale,
	}
	if ic == nil {
		return c
	}
	c.BlockSize, c.ConvKernel = ic.BlockSize, ic.ConvKernel
	c.RelLength, c.RelExtent = ic.RelLength, ic.RelExtent
	c.QKClip, c.RelClip, c.LogFloor, c.LogAlpha = ic.QKClip, ic.RelClip, ic.LogFloor, ic.LogAlpha
	c.SituBeta, c.SituLinBeta = ic.SituBeta, ic.SituLinBeta
	c.Loop, c.LoopStart, c.LoopEnd, c.LoopPass, c.GateRank = ic.Loop, ic.LoopStart, ic.LoopEnd, ic.LoopPass, ic.GateRank
	return c
}
