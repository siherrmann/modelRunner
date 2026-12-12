package llm

import (
	"fmt"
	"math"
	"strings"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// Layer blobs of the Qwen4 MoE family (formats.Qwen4Config), read from the Hugging Face checkpoint. Every tensor is an
// Extra role of the layer layout. The projections are requantized to Q8_0 (Q4_K when that weight quant is asked for);
// norms, the router, the per-stream gate projections and the DeltaNet scalars stay fp32. A few tensors are stored
// transformed so the graph needs no extra op:
//
//   - the stream-mixing down projections and the injection projections carry the 1/hc_count the reference divides
//     their outputs by (a power of two, so the result is exact);
//   - the DeltaNet value heads are reordered from the reference's grouped order (value head h reads key head
//     h / (nv/nk)) to the tiled order gated_delta_rule_kernel reads (value head h reads key head h % nk), in every
//     tensor that has a value-head axis;
//   - A_log is stored as -exp(A_log), with dt_bias and the gated norm right behind it (the OP_GATED_DELTA_RULE layout);
//   - the dilated PLE convolution is stored as a plain causal convolution whose taps between the dilated ones are zero.
//
// The routed experts live in the expert store (experts_qwen4.go), the PLE n-gram table stays in the checkpoint
// (qwen4PLE.go). Layer 0 also carries the final stream mixer.

// qwen4Store is how one tensor of a Qwen4 layer blob is stored.
type qwen4Store int

const (
	qwen4F32 qwen4Store = iota // fp32
	qwen4Q8                    // Q8_0 GEMM weight
	qwen4Q4K                   // Q4_K GEMM weight
)

// qwen4Entry is one tensor of a layer blob: its role, its size in values and how to read it (already transformed).
type qwen4Entry struct {
	role  string
	n     int
	k     int // input width of a GEMM weight (0 for vectors)
	store qwen4Store
	load  func() ([]float32, error)
}

// qwen4Prefix is the tensor name prefix of the text model.
const qwen4Prefix = "model.language_model."

// qwen4LayerName is the checkpoint name of a tensor of decoder layer l.
func qwen4LayerName(l int, suffix string) string {
	return fmt.Sprintf("%slayers.%d.%s", qwen4Prefix, l, suffix)
}

// qwen4Read reads a tensor as fp32: fp32 and bf16 directly, FP8 e4m3 scaled by its 128x128 weight_scale_inv blocks
// when the checkpoint has them.
func qwen4Read(ex formats.LayerWeightExtractor, name string, want int) ([]float32, error) {
	t, ok := ex.GetTensorInfo(name)
	if !ok {
		return nil, fmt.Errorf("qwen4: tensor %s is missing", name)
	}
	if n := tensorElems(t); n != want {
		return nil, fmt.Errorf("qwen4: tensor %s holds %d values, want %d", name, n, want)
	}
	out := make([]float32, want)
	if t.Type == safetensors.TYPE_F_8_E_4_M_3 {
		if len(t.Data) != want {
			return nil, fmt.Errorf("qwen4: FP8 tensor %s is %d bytes, want %d", name, len(t.Data), want)
		}
		for i, b := range t.Data {
			out[i] = safetensors.F8E4M3ToFloat32(b)
		}
		if s, ok := ex.GetTensorInfo(strings.TrimSuffix(name, ".weight") + ".weight_scale_inv"); ok && len(t.Dims) == 2 {
			scale, err := qwen4Read(ex, s.Name, tensorElems(s))
			if err != nil {
				return nil, err
			}
			if err := qwen4BlockScale(out, int(t.Dims[0]), int(t.Dims[1]), scale, s.Dims); err != nil {
				return nil, fmt.Errorf("qwen4: %s: %w", name, err)
			}
		}
		return out, nil
	}
	if err := formats.DequantizeTensor(t, formats.Float32SliceToBytes(out)); err != nil {
		return nil, fmt.Errorf("qwen4: %s: %w", name, err)
	}
	return out, nil
}

// qwen4BlockScale multiplies a rows x cols matrix by its block scales: element (r, c) by scale[r/128][c/128].
func qwen4BlockScale(v []float32, rows, cols int, scale []float32, dims []uint64) error {
	const blk = 128
	br, bc := (rows+blk-1)/blk, (cols+blk-1)/blk
	if len(dims) != 2 || int(dims[0]) != br || int(dims[1]) != bc || len(scale) != br*bc {
		return fmt.Errorf("block scale is %v, want [%d %d]", dims, br, bc)
	}
	for r := 0; r < rows; r++ {
		row := v[r*cols : (r+1)*cols]
		srow := scale[(r/blk)*bc:]
		for c := range row {
			row[c] *= srow[c/blk]
		}
	}
	return nil
}

// qwen4PermuteHeadRows reorders the nk*rep head blocks of headRows rows each, starting at row off of a matrix with
// cols columns, from grouped order (block kh*rep+j) to tiled order (block j*nk+kh).
func qwen4PermuteHeadRows(v []float32, cols, headRows, off, nk, rep int) {
	blk := headRows * cols
	base := off * cols
	src := append([]float32(nil), v[base:base+nk*rep*blk]...)
	for kh := 0; kh < nk; kh++ {
		for j := 0; j < rep; j++ {
			from, to := (kh*rep+j)*blk, (j*nk+kh)*blk
			copy(v[base+to:base+to+blk], src[from:from+blk])
		}
	}
}

// qwen4PermuteHeadCols is qwen4PermuteHeadRows for the column axis of a rows x cols matrix (heads of headCols columns).
func qwen4PermuteHeadCols(v []float32, rows, cols, headCols, nk, rep int) {
	tmp := make([]float32, cols)
	for r := 0; r < rows; r++ {
		row := v[r*cols : (r+1)*cols]
		copy(tmp, row)
		for kh := 0; kh < nk; kh++ {
			for j := 0; j < rep; j++ {
				from, to := (kh*rep+j)*headCols, (j*nk+kh)*headCols
				copy(row[to:to+headCols], tmp[from:from+headCols])
			}
		}
	}
}

// qwen4ConvTaps is the width every stored Qwen4 convolution is spread to (graphs.Qwen4Config.ConvTaps): the PLE
// convolution with its dilation spread out, or the DeltaNet kernel if that is wider.
func qwen4ConvTaps(cfg formats.ModelConfig) int {
	q := cfg.Qwen4
	return max((q.PLEConvKernel-1)*q.NgramSize+1, int(cfg.SSMConvKernel))
}

// qwen4SpreadTaps spreads the k taps of a dilated depthwise causal convolution over channels channels into a plain
// one of taps taps: the last tap (the current position) stays last, tap i lands dilation*(k-1-i) before it, and the
// taps between and before stay zero.
func qwen4SpreadTaps(w []float32, channels, k, dilation, taps int) []float32 {
	out := make([]float32, channels*taps)
	for c := 0; c < channels; c++ {
		for i := 0; i < k; i++ {
			out[c*taps+taps-1-dilation*(k-1-i)] = w[c*k+i]
		}
	}
	return out
}

// qwen4Scaled returns a loader that multiplies what load reads by s.
func qwen4Scaled(load func() ([]float32, error), s float32) func() ([]float32, error) {
	return func() ([]float32, error) {
		v, err := load()
		for i := range v {
			v[i] *= s
		}
		return v, err
	}
}

// qwen4GEMMStore picks the format of a GEMM weight of k inputs: Q4_K when asked for and the shape allows it, else Q8_0.
func qwen4GEMMStore(quantType string, n, k int) qwen4Store {
	switch strings.ToLower(quantType) {
	case "q4_k", "q4_k_m", "q4_k_s":
		if k%256 == 0 && n%256 == 0 {
			return qwen4Q4K
		}
	}
	return qwen4Q8
}

// qwen4LayerPlan lists the tensors of layer l in blob order.
func qwen4LayerPlan(ex formats.LayerWeightExtractor, l int, cfg formats.ModelConfig, quantType string) ([]qwen4Entry, error) {
	q := cfg.Qwen4
	if q == nil {
		return nil, fmt.Errorf("qwen4: layer %d: the model config carries no Qwen4 section", l)
	}
	H, S := int(cfg.EmbeddingDim), q.HCCount
	HS := H * S
	taps := qwen4ConvTaps(cfg)
	quarter := 1 / float32(S)
	var out []qwen4Entry
	read := func(name string, n int) func() ([]float32, error) {
		return func() ([]float32, error) { return qwen4Read(ex, name, n) }
	}
	vec := func(role, name string, n int) {
		out = append(out, qwen4Entry{role: role, n: n, store: qwen4F32, load: read(name, n)})
	}
	f32mat := func(role string, n, k int, load func() ([]float32, error)) {
		out = append(out, qwen4Entry{role: role, n: n, k: k, store: qwen4F32, load: load})
	}
	gemm := func(role string, n, k int, load func() ([]float32, error)) {
		out = append(out, qwen4Entry{role: role, n: n, k: k, store: qwen4GEMMStore(quantType, n, k), load: load})
	}
	mixer := func(prefix, role string, inject bool) {
		vec(role+"_norm", prefix+".hc_norm.weight", HS)
		gemm(role+"_down", q.HCLowRank*HS, HS, qwen4Scaled(read(prefix+".input_mix_weight_down.weight", q.HCLowRank*HS), quarter))
		gemm(role+"_up", HS*q.HCLowRank, q.HCLowRank, read(prefix+".input_mix_weight_up.weight", HS*q.HCLowRank))
		if inject {
			f32mat(role+"_inject", S*HS, HS, qwen4Scaled(read(prefix+".block_inject_weight.weight", S*HS), quarter))
		}
	}
	name := func(s string) string { return qwen4LayerName(l, s) }

	for _, p := range q.PLELayers {
		if p != l {
			continue
		}
		E := q.PLEEmbedDim
		gemm("ple_key", HS*E, E, read(name("ple.key_proj.weight"), HS*E))
		gemm("ple_value", H*E, E, read(name("ple.value_proj.weight"), H*E))
		vec("ple_norm_key", name("ple.norm_key.weight"), HS)
		vec("ple_norm_query", name("ple.norm_query.weight"), HS)
		vec("ple_norm_conv", name("ple.norm_conv.weight"), HS)
		f32mat("ple_conv", HS*taps, 0, func() ([]float32, error) {
			w, err := qwen4Read(ex, name("ple.conv1d.weight"), HS*q.PLEConvKernel)
			if err != nil {
				return nil, err
			}
			return qwen4SpreadTaps(w, HS, q.PLEConvKernel, q.NgramSize, taps), nil
		})
	}

	mixer(name("attn_hyper_connection"), "attn_hc", true)
	if l < len(cfg.LayerIsLinearAttn) && cfg.LayerIsLinearAttn[l] {
		nk, nv, hd := int(cfg.SSMGroupCount), int(cfg.SSMTimeStepRank), int(cfg.SSMStateSize)
		rep := nv / nk
		keyDim, valDim := nk*hd, nv*hd
		convDim := 2*keyDim + valDim
		permRows := func(load func() ([]float32, error), cols, headRows, off int) func() ([]float32, error) {
			return func() ([]float32, error) {
				v, err := load()
				if err == nil {
					qwen4PermuteHeadRows(v, cols, headRows, off, nk, rep)
				}
				return v, err
			}
		}
		gemm("ssm_qkv", convDim*H, H, permRows(read(name("linear_attn.in_proj_qkv.weight"), convDim*H), H, hd, 2*keyDim))
		gemm("ssm_z", valDim*H, H, permRows(read(name("linear_attn.in_proj_z.weight"), valDim*H), H, hd, 0))
		f32mat("ssm_beta", nv*H, H, permRows(read(name("linear_attn.in_proj_b.weight"), nv*H), H, 1, 0))
		f32mat("ssm_alpha", nv*H, H, permRows(read(name("linear_attn.in_proj_a.weight"), nv*H), H, 1, 0))
		k := int(cfg.SSMConvKernel)
		conv := permRows(read(name("linear_attn.conv1d.weight"), convDim*k), k, hd, 2*keyDim)
		f32mat("ssm_conv", convDim*taps, 0, func() ([]float32, error) {
			w, err := conv()
			if err != nil {
				return nil, err
			}
			return qwen4SpreadTaps(w, convDim, k, 1, taps), nil
		})
		f32mat("ssm_a_dt_norm", 2*nv+hd, 0, func() ([]float32, error) {
			a, err := qwen4Read(ex, name("linear_attn.A_log"), nv)
			if err != nil {
				return nil, err
			}
			dt, err := qwen4Read(ex, name("linear_attn.dt_bias"), nv)
			if err != nil {
				return nil, err
			}
			norm, err := qwen4Read(ex, name("linear_attn.norm.weight"), hd)
			if err != nil {
				return nil, err
			}
			for i := range a {
				a[i] = -float32(math.Exp(float64(a[i])))
			}
			qwen4PermuteHeadRows(a, 1, 1, 0, nk, rep)
			qwen4PermuteHeadRows(dt, 1, 1, 0, nk, rep)
			return append(append(a, dt...), norm...), nil
		})
		gemm("ssm_out", H*valDim, valDim, func() ([]float32, error) {
			v, err := qwen4Read(ex, name("linear_attn.out_proj.weight"), H*valDim)
			if err == nil {
				qwen4PermuteHeadCols(v, H, valDim, hd, nk, rep)
			}
			return v, err
		})
	} else {
		nh, nkv, hd := int(cfg.HeadCount), int(cfg.KVHeadCount), int(cfg.HeadDim)
		gemm("attn_q", 2*nh*hd*H, H, read(name("self_attn.q_proj.weight"), 2*nh*hd*H))
		gemm("attn_k", nkv*hd*H, H, read(name("self_attn.k_proj.weight"), nkv*hd*H))
		gemm("attn_v", nkv*hd*H, H, read(name("self_attn.v_proj.weight"), nkv*hd*H))
		gemm("attn_output", H*nh*hd, nh*hd, read(name("self_attn.o_proj.weight"), H*nh*hd))
		vec("attn_q_norm", name("self_attn.q_norm.weight"), hd)
		vec("attn_k_norm", name("self_attn.k_norm.weight"), hd)
		if q.IndexerHeads > 0 {
			// index_qk_proj stacks the query heads over the one key head; they feed different ops, so they are
			// stored as two projections.
			qd, ih := q.IndexerHeads*q.IndexerHeadDim, (q.IndexerHeads+1)*q.IndexerHeadDim
			qk := read(name("self_attn.indexer.index_qk_proj.weight"), ih*H)
			gemm("idx_q", qd*H, H, qwen4Slice(qk, 0, qd*H))
			gemm("idx_k", q.IndexerHeadDim*H, H, qwen4Slice(qk, qd*H, ih*H))
			vec("idx_q_norm", name("self_attn.indexer.q_layernorm.weight"), q.IndexerHeadDim)
			vec("idx_k_norm", name("self_attn.indexer.k_layernorm.weight"), q.IndexerHeadDim)
		}
	}

	mixer(name("mlp_hyper_connection"), "mlp_hc", true)
	E, sff := int(cfg.RoutedExperts), int(cfg.SharedExpertFF)
	f32mat("ffn_gate_inp", E*H, H, read(name("mlp.gate.weight"), E*H))
	if sff > 0 {
		gemm("shexp_gate", sff*H, H, read(name("mlp.shared_expert.gate_proj.weight"), sff*H))
		gemm("shexp_up", sff*H, H, read(name("mlp.shared_expert.up_proj.weight"), sff*H))
		gemm("shexp_down", H*sff, sff, read(name("mlp.shared_expert.down_proj.weight"), H*sff))
		f32mat("shexp_gate_inp", H, H, read(name("mlp.shared_expert_gate.weight"), H))
	}
	if l == 0 {
		mixer(qwen4Prefix+"hyper_connection_mixer", "out_hc", false)
	}
	return out, nil
}

// qwen4Slice loads what load loads and keeps elements [lo, hi).
func qwen4Slice(load func() ([]float32, error), lo, hi int) func() ([]float32, error) {
	return func() ([]float32, error) {
		v, err := load()
		if err != nil {
			return nil, err
		}
		if hi > len(v) || lo > hi {
			return nil, fmt.Errorf("qwen4: slice [%d, %d) of %d values", lo, hi, len(v))
		}
		return v[lo:hi], nil
	}
}

// qwen4EntryBytes is the blob size of one entry.
func qwen4EntryBytes(e qwen4Entry) int64 {
	switch e.store {
	case qwen4Q8:
		return formats.Q8_0BytesForElemCount(e.n)
	case qwen4Q4K:
		return formats.Q4_KBytesForElemCount(e.n)
	}
	return int64(e.n) * 4
}

// qwen4EntryQuant is the backend format of one entry.
func qwen4EntryQuant(e qwen4Entry) backend.QuantType {
	switch e.store {
	case qwen4Q8:
		return backend.QUANT_Q_8_0
	case qwen4Q4K:
		return backend.QUANT_Q_4_K
	}
	return backend.QUANT_FP_32
}

// qwen4Offsets places the entries of a plan (inklingAlign-aligned, like the Inkling blobs) and returns the total size.
func qwen4Offsets(plan []qwen4Entry) ([]int64, int64) {
	offs := make([]int64, len(plan))
	var cur int64
	for i, e := range plan {
		offs[i] = cur
		cur += (qwen4EntryBytes(e) + inklingAlign - 1) / inklingAlign * inklingAlign
	}
	return offs, cur
}

// computeQwen4LayerLayout is computeLayerLayout for the Qwen4 family: every tensor is an Extra role.
func computeQwen4LayerLayout(ex formats.LayerWeightExtractor, l int, cfg formats.ModelConfig, quantType string) (gkvcache.TransformerWeightsLayout, error) {
	plan, err := qwen4LayerPlan(ex, l, cfg, quantType)
	if err != nil {
		return gkvcache.TransformerWeightsLayout{}, err
	}
	offs, total := qwen4Offsets(plan)
	linear := l < len(cfg.LayerIsLinearAttn) && cfg.LayerIsLinearAttn[l]
	lay := gkvcache.TransformerWeightsLayout{
		HiddenDim: int(cfg.EmbeddingDim), NumHeads: int(cfg.HeadCount), NumKVHeads: int(cfg.KVHeadCount), HeadDim: int(cfg.HeadDim),
		IntermediateDim:    int(cfg.RoutedExpertFF),
		InputRMSNormOffset: -1, WqOffset: -1, WqBiasOffset: -1, WkOffset: -1, WkBiasOffset: -1, WvOffset: -1, WvBiasOffset: -1, WoOffset: -1,
		PostRMSNormOffset: -1, PostAttnRMSNormOffset: -1, FFNRMSNormOffset: -1, PostFFWRMSNormOffset: -1, PostLayerNormOffset: -1, PostNormOffset: -1,
		WgateOffset: -1, WupOffset: -1, WdownOffset: -1, InpGateOffset: -1, ProjOffset: -1, WqNormOffset: -1, WkNormOffset: -1,
		RouterOffset: -1, SinksOffset: -1, SSMConv1DOffset: -1, SSMQKVOffset: -1, SSMGateOffset: -1, SSMAlphaOffset: -1, SSMBetaOffset: -1,
		SSMAOffset: -1, SSMDtBiasOffset: -1, SSMNormOffset: -1, SSMOutOffset: -1,
		TotalBytes: total, LayerOutputScale: 1, RMSNormEPS: cfg.RMSNormEPS, NormType: 0, RefKVLayer: l,
		RoPETheta: cfg.RopeTheta, IsLinearAttn: linear, NumVHeads: int(cfg.SSMTimeStepRank), NumKHeads: int(cfg.SSMGroupCount),
		SSMStateSize: int(cfg.SSMStateSize),
		IsMoE:        true, NumExperts: int(cfg.RoutedExperts), ExpertsUsed: int(cfg.RoutedExpertsUsed), RouterQuant: backend.QUANT_FP_32,
		Extra: map[string]gkvcache.ExtraTensor{},
	}
	if l < len(cfg.LayerRotaryDims) {
		lay.RotaryDim = int(cfg.LayerRotaryDims[l])
	}
	for i, e := range plan {
		lay.Extra[e.role] = gkvcache.ExtraTensor{Offset: offs[i], Quant: qwen4EntryQuant(e)}
		if e.role == "ffn_gate_inp" {
			lay.RouterOffset = offs[i]
		}
	}
	return lay, nil
}

// packQwen4LayerData builds the layer blob of computeQwen4LayerLayout.
func packQwen4LayerData(ex formats.LayerWeightExtractor, l int, cfg formats.ModelConfig, layout gkvcache.TransformerWeightsLayout, quantType string) ([]byte, error) {
	plan, err := qwen4LayerPlan(ex, l, cfg, quantType)
	if err != nil {
		return nil, err
	}
	offs, total := qwen4Offsets(plan)
	if total != layout.TotalBytes {
		return nil, fmt.Errorf("qwen4: layer %d blob is %d bytes, the layout says %d", l, total, layout.TotalBytes)
	}
	buf := make([]byte, total)
	for i, e := range plan {
		v, err := e.load()
		if err != nil {
			return nil, fmt.Errorf("qwen4: layer %d %s: %w", l, e.role, err)
		}
		if len(v) != e.n {
			return nil, fmt.Errorf("qwen4: layer %d %s: %d values, want %d", l, e.role, len(v), e.n)
		}
		dst := buf[offs[i] : offs[i]+qwen4EntryBytes(e)]
		raw := formats.Float32SliceToBytes(v)
		switch e.store {
		case qwen4F32:
			copy(dst, raw)
		case qwen4Q8:
			err = formats.QuantizeF32ToQ8_0Bytes(raw, dst)
		case qwen4Q4K:
			err = formats.QuantizeF32ToQ4_KBytes(raw, dst)
		}
		if err != nil {
			return nil, fmt.Errorf("qwen4: layer %d %s: %w", l, e.role, err)
		}
	}
	return buf, nil
}

// qwen4GraphConfig is the model part of graphs.Qwen4Config (the dispatch shape, quant fallback, KV slots and the
// expert matrix size are set per call by the batched generator).
func qwen4GraphConfig(cfg formats.ModelConfig) graphs.Qwen4Config {
	c := graphs.Qwen4Config{
		HiddenDim: int(cfg.EmbeddingDim), NHeads: int(cfg.HeadCount), NKVHeads: int(cfg.KVHeadCount), HeadDim: int(cfg.HeadDim),
		RopeTheta: cfg.RopeTheta, NumVHeads: int(cfg.SSMTimeStepRank), NumKHeads: int(cfg.SSMGroupCount), DeltaHeadDim: int(cfg.SSMStateSize),
		NumExperts: int(cfg.RoutedExperts), TopK: int(cfg.RoutedExpertsUsed),
		ExpertInter: int(cfg.RoutedExpertFF), SharedInter: int(cfg.SharedExpertFF), RMSNormEPS: cfg.RMSNormEPS,
		LayerIsLinearAttn: cfg.LayerIsLinearAttn,
	}
	if len(cfg.LayerRotaryDims) > 0 {
		c.RotaryDim = int(cfg.LayerRotaryDims[0])
	}
	if q := cfg.Qwen4; q != nil {
		c.Streams, c.LowRank, c.PLELayers, c.PLEEmbedDim = q.HCCount, q.HCLowRank, q.PLELayers, q.PLEEmbedDim
		c.ConvTaps = qwen4ConvTaps(cfg)
		c.IndexerHeads, c.IndexerHeadDim = q.IndexerHeads, q.IndexerHeadDim
		c.IndexerBudget, c.IndexerCompress = q.IndexerBudget, q.IndexerCompress
	}
	return c
}
