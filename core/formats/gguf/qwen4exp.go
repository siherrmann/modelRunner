package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// GGUFs of Qwen4 (llama.cpp architecture "qwen4exp"). An ordinary one has every tensor in a ggml type of its own. The
// TernaryNet one (their fork) has the routed experts in the ternary T3_2 and five-level P5_1 types, split per projection into
// a lo and a hi stack with an expert -> stack row map each; the dense weights in U27_1 (U81_1 for the most used rows of the
// LM head); most matmul weights Hadamard-folded (prism.hadamard.*).
//
// Qwen4Exp presents it under the names and values of the Hugging Face Qwen4 MoE checkpoint, which the engine already
// loads (modalities/llm qwen4Layout.go), by undoing what the conversion did to every dense tensor: the Hadamard fold
// (W = W_f H D, so each row is transformed and then signed), the merges of matmuls that share an input, the +1 on the
// zero-centred gammas, the tiled value-head order of the DeltaNet tensors and -exp of A_log. The routed experts stay
// as the file stores them: an ordinary file's stacks under their GGUF names, the ternary ones expert by expert (Expert),
// still folded, so that their inputs are rotated at run time (ExpertRotation). token_embd and output are served under their
// GGUF names as stored, or as Q8_0, which holds U27_1 and U81_1 codes exactly.

// qwen4ExpArch is the llama.cpp architecture name of the file.
const qwen4ExpArch = "qwen4exp"

// qwen4ExpPrefix is the Hugging Face name prefix of the text model.
const qwen4ExpPrefix = "model.language_model."

// IsQwen4Exp reports whether a parsed GGUF is the qwen4exp architecture.
func IsQwen4Exp(r *Reader) bool {
	a, _ := r.GetMetadataString("general.architecture")
	return a == qwen4ExpArch
}

// Qwen4Exp is the Hugging Face view of a qwen4exp GGUF (see the comment above). It implements
// formats.LayerWeightExtractor; GetTensorInfo builds a tensor when it is asked for.
type Qwen4Exp struct {
	main    *Reader
	cfg     formats.ModelConfig
	rot     *formats.Hadamard
	tensors map[string]func() (formats.TensorInfo, error)
}

// Qwen4ExpExpert is one routed expert as the file stores it: the ggml type of its gate and up matrices and of its down
// matrix, and the matrices' bytes (views of the mapped file).
type Qwen4ExpExpert struct {
	GateUpType, DownType uint32
	Gate, Up, Down       []byte
}

// OpenQwen4Exp builds the view over a parsed file, which stays the caller's to close. Every source tensor is checked for
// presence, type and shape here, so the loaders cannot fail later.
func OpenQwen4Exp(main *Reader) (*Qwen4Exp, error) {
	if !IsQwen4Exp(main) {
		return nil, fmt.Errorf("qwen4exp: the file is not the %s architecture", qwen4ExpArch)
	}
	cfg, err := qwen4ExpConfig(main)
	if err != nil {
		return nil, err
	}
	rot, err := main.Hadamard()
	if err != nil {
		return nil, fmt.Errorf("qwen4exp: %w", err)
	}
	if rot != nil && rot.InverseEmbed {
		return nil, fmt.Errorf("qwen4exp: an inverse-rotated token embedding is not supported")
	}
	q := &Qwen4Exp{main: main, cfg: cfg, rot: rot, tensors: map[string]func() (formats.TensorInfo, error){}}
	if err := q.build(); err != nil {
		return nil, err
	}
	return q, nil
}

// Reader is the parsed file.
func (q *Qwen4Exp) Reader() *Reader { return q.main }

// Tiered reports whether the routed experts have the ternary formats, each expert its own (Expert). Otherwise they are stacks
// of one format under their GGUF names.
func (q *Qwen4Exp) Tiered() bool {
	t := q.main.Tensors()["blk.0.ffn_down_exps.weight"].Type
	return t == formats.GGML_TYPE_T3_2 || t == formats.GGML_TYPE_P5_1
}

// ReleasePageCache drops the page cache of the checkpoint.
func (q *Qwen4Exp) ReleasePageCache() error { return q.main.ReleasePageCache() }

// GetModelConfig implements formats.LayerWeightExtractor.
func (q *Qwen4Exp) GetModelConfig() formats.ModelConfig { return q.cfg }

// ExtractLayerWeights implements formats.LayerWeightExtractor; the Qwen4 plan reads tensors by name instead.
func (q *Qwen4Exp) ExtractLayerWeights(int) (map[string][]byte, error) {
	return nil, fmt.Errorf("qwen4exp: layer weights are read by name (GetTensorInfo)")
}

// GetNonLayerWeights implements formats.LayerWeightExtractor; there are none besides the named tensors.
func (q *Qwen4Exp) GetNonLayerWeights() (map[string][]byte, error) { return map[string][]byte{}, nil }

// GetTensorInfo implements formats.LayerWeightExtractor: the tensor of a Hugging Face name (or token_embd.weight /
// output.weight), built now. Every source was checked when the view was built, so a build cannot fail on a valid file;
// a file that changed underneath reads as a missing tensor.
func (q *Qwen4Exp) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	f, ok := q.tensors[name]
	if !ok {
		return formats.TensorInfo{}, false
	}
	t, err := f()
	if err != nil {
		return formats.TensorInfo{}, false
	}
	t.Name = name
	return t, true
}

// ExpertRotation is the activation rotation the routed experts were folded with (nil when they are not folded): the
// global block of the file and the sign vector of each input width.
func (q *Qwen4Exp) ExpertRotation() *formats.Hadamard {
	if q.rot == nil || !q.rot.Folded["blk.0.ffn_down_exps.weight"] {
		return nil
	}
	return &formats.Hadamard{Block: q.rot.Block, Signs: q.rot.Signs, Widths: q.rot.Widths}
}

// Expert returns routed expert e of layer l.
func (q *Qwen4Exp) Expert(l, e int) (Qwen4ExpExpert, error) {
	var x Qwen4ExpExpert
	var err error
	if x.GateUpType, x.Gate, err = q.expertMatrix(l, e, "gate", "gu"); err != nil {
		return x, err
	}
	if _, x.Up, err = q.expertMatrix(l, e, "up", "gu"); err != nil {
		return x, err
	}
	x.DownType, x.Down, err = q.expertMatrix(l, e, "down", "down")
	return x, err
}

// expertMatrix finds expert e's proj matrix of layer l in the lo or the hi stack through the map named by mapKind.
func (q *Qwen4Exp) expertMatrix(l, e int, proj, mapKind string) (uint32, []byte, error) {
	for _, tier := range []string{"lo", "hi"} {
		row, err := q.expertRow(l, e, mapKind, tier)
		if err != nil {
			return 0, nil, err
		}
		if row < 0 {
			continue
		}
		name := fmt.Sprintf("blk.%d.ffn_%s_exps.weight", l, proj)
		if tier == "hi" {
			name = fmt.Sprintf("blk.%d.ffn_%s_exps_hi.weight", l, proj)
		}
		t, ok := q.main.Tensors()[name]
		if !ok || len(t.Dims) != 3 || row >= intconv.To[int](t.Dims[2]) {
			return 0, nil, fmt.Errorf("qwen4exp: layer %d expert %d: %s has no row %d", l, e, name, row)
		}
		per := len(t.Data) / intconv.To[int](t.Dims[2])
		return t.Type, t.Data[row*per : (row+1)*per], nil
	}
	return 0, nil, fmt.Errorf("qwen4exp: layer %d expert %d: no stack holds its %s matrix", l, e, proj)
}

// expertRow is expert e's row in the tier stack of layer l (-1: not in this stack). A layer without a hi stack keeps
// every expert in the lo stack in order.
func (q *Qwen4Exp) expertRow(l, e int, mapKind, tier string) (int, error) {
	t, ok := q.main.Tensors()[fmt.Sprintf("blk.%d.ffn_%s_map_%s.weight", l, mapKind, tier)]
	if !ok {
		if tier == "lo" {
			return e, nil
		}
		return -1, nil
	}
	if t.Type != 0 || len(t.Data) != 4*int(q.cfg.RoutedExperts) {
		return 0, fmt.Errorf("qwen4exp: layer %d: %s is not %d fp32 entries", l, t.Name, q.cfg.RoutedExperts)
	}
	v := math.Float32frombits(binary.LittleEndian.Uint32(t.Data[4*e:]))
	if v != float32(int(v)) {
		return 0, fmt.Errorf("qwen4exp: layer %d: %s entry %d is %v", l, t.Name, e, v)
	}
	return int(v), nil
}

// qwen4ExpConfig reads the model config of a qwen4exp file. The MTP block the file appends is not part of the model
// the engine runs.
func qwen4ExpConfig(r *Reader) (formats.ModelConfig, error) {
	a := qwen4ExpArch + "."
	u := func(k string) int {
		v, _ := r.GetMetadataUint32(a + k)
		return int(v)
	}
	f := func(k string) float32 {
		v, _ := r.GetMetadataFloat32(a + k)
		return v
	}
	blocks, mtp := u("block_count"), u("nextn_predict_layers")
	L := blocks - mtp
	recurrent, _ := r.GetMetadataBoolSlice(a + "attention.recurrent_layers")
	ratios, _ := r.GetMetadataUint32Slice(a + "attention.compress_ratios")
	pleLayers, _ := r.GetMetadataUint32Slice(a + "ple.layers")
	tokens, _ := r.GetMetadataStringSlice("tokenizer.ggml.tokens")
	H, kl, rotDims := u("embedding_length"), u("attention.key_length"), u("rope.dimension_count")
	nv, nk := u("ssm.time_step_rank"), u("ssm.group_count")
	if L <= 0 || H <= 0 || kl <= 0 || len(recurrent) < L || nk <= 0 || nv%nk != 0 || len(tokens) == 0 {
		return formats.ModelConfig{}, fmt.Errorf("qwen4exp: the metadata misses or contradicts a required shape")
	}
	eos, ok := r.GetMetadataUint32(a + "ple.eos_token_id")
	if !ok && len(pleLayers) > 0 {
		return formats.ModelConfig{}, fmt.Errorf("qwen4exp: the per-layer embedding has no ple.eos_token_id")
	}
	cfg := formats.ModelConfig{
		Architecture: "qwen4", EmbeddingDim: intconv.To[uint32](H), BlockCount: intconv.To[uint32](L), TotalBlockCount: intconv.To[uint32](L),
		HeadCount: intconv.To[uint32](u("attention.head_count")), KVHeadCount: intconv.To[uint32](u("attention.head_count_kv")), HeadDim: intconv.To[uint32](kl),
		VocabularySize: intconv.To[uint32](len(tokens)), ContextLength: intconv.To[uint32](u("context_length")),
		RMSNormEPS: f("attention.layer_norm_rms_epsilon"), RopeTheta: f("rope.freq_base"),
		PartialRotaryFactor: float32(rotDims) / float32(kl), ScalingFactor: 1, ActivationType: "silu",
		RoutedExperts: intconv.To[uint32](u("expert_count")), RoutedExpertsUsed: intconv.To[uint32](u("expert_used_count")),
		RoutedExpertFF: intconv.To[uint32](u("expert_feed_forward_length")), SharedExpertFF: intconv.To[uint32](u("expert_shared_feed_forward_length")),
		RouterRenorm: true, RouterScale: 1,
		SSMConvKernel: intconv.To[uint32](u("ssm.conv_kernel")), SSMGroupCount: intconv.To[uint32](nk), SSMInnerSize: intconv.To[uint32](u("ssm.inner_size")),
		SSMStateSize: intconv.To[uint32](u("ssm.state_size")), SSMTimeStepRank: intconv.To[uint32](nv),
		Qwen4: &formats.Qwen4Config{
			HCCount: u("hyper_connection.count"), HCLowRank: u("hyper_connection.low_rank"),
			NgramSize: u("ple.ngram_size"), HeadsPerNgram: u("ple.heads_per_ngram"), PLEConvKernel: u("ple.conv_kernel"),
			PLEEmbedDim: (u("ple.ngram_size") - 1) * u("ple.heads_per_ngram") * u("embedding_length_per_layer_input"),
			EOS:         eos, IndexerHeads: u("attention.indexer.head_count"), IndexerHeadDim: u("attention.indexer.key_length"),
			IndexerBudget: u("attention.indexer.top_k"),
		},
	}
	if cfg.RMSNormEPS <= 0 {
		cfg.RMSNormEPS = 1e-6
	}
	for _, p := range pleLayers {
		if int(p) >= L {
			return formats.ModelConfig{}, fmt.Errorf("qwen4exp: per-layer embedding layer %d is outside 0..%d", p, L-1)
		}
		cfg.Qwen4.PLELayers = append(cfg.Qwen4.PLELayers, int(p))
	}
	cfg.LayerIsLinearAttn = make([]bool, L)
	cfg.LayerIsMoE = make([]bool, L)
	cfg.LayerRotaryDims = make([]uint32, L)
	for l := 0; l < L; l++ {
		cfg.LayerIsLinearAttn[l] = recurrent[l]
		cfg.LayerIsMoE[l] = true
		cfg.LayerRotaryDims[l] = intconv.To[uint32](rotDims)
	}
	for l, c := range ratios { // 0 on the linear layers
		if was := cfg.Qwen4.IndexerCompress; was != 0 && c != 0 && int(c) != was {
			return formats.ModelConfig{}, fmt.Errorf("qwen4exp: layer %d compresses by %d, another layer by %d", l, c, was)
		}
		cfg.Qwen4.IndexerCompress = max(cfg.Qwen4.IndexerCompress, int(c))
	}
	if cfg.Qwen4.IndexerHeads > 0 && cfg.Qwen4.IndexerCompress == 0 {
		return formats.ModelConfig{}, fmt.Errorf("qwen4exp: the metadata has an indexer and no compression ratio for it")
	}
	return cfg, nil
}

// build registers a loader for every tensor of the Hugging Face checkpoint the engine reads, checking its sources.
func (q *Qwen4Exp) build() error {
	c, Q := q.cfg, q.cfg.Qwen4
	H, S := int(c.EmbeddingDim), Q.HCCount
	HS, LR := H*S, Q.HCLowRank
	nk, nv, hd := int(c.SSMGroupCount), int(c.SSMTimeStepRank), int(c.SSMStateSize)
	rep, keyDim, valDim := nv/nk, nk*hd, nv*hd
	convDim := 2*keyDim + valDim
	nh, nkv, ahd := int(c.HeadCount), int(c.KVHeadCount), int(c.HeadDim)
	ih, ihd := Q.IndexerHeads, Q.IndexerHeadDim
	E, sff := int(c.RoutedExperts), int(c.SharedExpertFF)
	tiered := q.Tiered()
	var errs []string
	check := func(err error) {
		if err != nil {
			errs = append(errs, err.Error())
		}
	}
	hf := func(name string, f func() (formats.TensorInfo, error)) { q.tensors[name] = f }
	mixer := func(prefix, norm, down, up string, inject bool) {
		check(q.need(norm, 0, HS))
		hf(prefix+".hc_norm.weight", q.f32(q.minusOne(q.dense(norm)), HS))
		if !inject {
			check(q.need(down, 0, LR*HS))
			hf(prefix+".input_mix_weight_down.weight", q.f32(q.dense(down), LR, HS))
		} else {
			check(q.need(down, 0, (LR+S)*HS))
			hf(prefix+".input_mix_weight_down.weight", q.f32(q.rows(q.dense(down), HS, 0, LR), LR, HS))
			hf(prefix+".block_inject_weight.weight", q.f32(q.rows(q.dense(down), HS, LR, LR+S), S, HS))
		}
		check(q.need(up, 0, HS*LR))
		hf(prefix+".input_mix_weight_up.weight", q.f32(q.dense(up), HS, LR))
	}
	for l := 0; l < int(c.BlockCount); l++ {
		g := func(s string) string { return fmt.Sprintf("blk.%d.%s", l, s) }
		p := func(s string) string { return fmt.Sprintf("%slayers.%d.%s", qwen4ExpPrefix, l, s) }
		mixer(p("attn_hyper_connection"), g("hc_attn_norm.weight"), g("hc_attn_down_inject.weight"), g("hc_attn_up.weight"), true)
		mixer(p("mlp_hyper_connection"), g("hc_ffn_norm.weight"), g("hc_ffn_down_inject.weight"), g("hc_ffn_up.weight"), true)
		for _, pl := range Q.PLELayers {
			if pl != l {
				continue
			}
			E := Q.PLEEmbedDim
			for _, n := range [][2]string{{"ple_key.weight", "ple.key_proj.weight"}, {"ple_value.weight", "ple.value_proj.weight"}} {
				rows := HS
				if n[0] == "ple_value.weight" {
					rows = H
				}
				check(q.need(g(n[0]), 0, rows*E))
				hf(p(n[1]), q.f32(q.dense(g(n[0])), rows, E))
			}
			for _, n := range []string{"norm_key", "norm_query", "norm_conv"} {
				check(q.need(g("ple_"+n+".weight"), 0, HS))
				hf(p("ple."+n+".weight"), q.f32(q.minusOne(q.dense(g("ple_"+n+".weight"))), HS))
			}
			check(q.need(g("ple_conv1d.weight"), 0, HS*Q.PLEConvKernel))
			hf(p("ple.conv1d.weight"), q.f32(q.dense(g("ple_conv1d.weight")), HS, 1, Q.PLEConvKernel))
			check(q.pleTable(p("ple.ple_embedding.")))
		}
		if c.LayerIsLinearAttn[l] {
			check(q.need(g("attn_qkv_gate.weight"), 0, (convDim+valDim)*H))
			qkvz := q.dense(g("attn_qkv_gate.weight"))
			hf(p("linear_attn.in_proj_qkv.weight"), q.f32(q.untile(q.rows(qkvz, H, 0, convDim), H, hd, 2*keyDim, nk, rep), convDim, H))
			hf(p("linear_attn.in_proj_z.weight"), q.f32(q.untile(q.rows(qkvz, H, convDim, convDim+valDim), H, hd, 0, nk, rep), valDim, H))
			check(q.need(g("ssm_beta_alpha.weight"), 0, 2*nv*H))
			ba := q.dense(g("ssm_beta_alpha.weight"))
			hf(p("linear_attn.in_proj_b.weight"), q.f32(q.untile(q.rows(ba, H, 0, nv), H, 1, 0, nk, rep), nv, H))
			hf(p("linear_attn.in_proj_a.weight"), q.f32(q.untile(q.rows(ba, H, nv, 2*nv), H, 1, 0, nk, rep), nv, H))
			K := int(c.SSMConvKernel)
			check(q.need(g("ssm_conv1d.weight"), 0, convDim*K))
			hf(p("linear_attn.conv1d.weight"), q.f32(q.untile(q.dense(g("ssm_conv1d.weight")), K, hd, 2*keyDim, nk, rep), convDim, 1, K))
			check(q.need(g("ssm_a"), 0, nv))
			hf(p("linear_attn.A_log"), q.f32(q.untile(q.aLog(q.dense(g("ssm_a"))), 1, 1, 0, nk, rep), nv))
			check(q.need(g("ssm_dt.bias"), 0, nv))
			hf(p("linear_attn.dt_bias"), q.f32(q.untile(q.dense(g("ssm_dt.bias")), 1, 1, 0, nk, rep), nv))
			check(q.need(g("ssm_norm.weight"), 0, hd))
			hf(p("linear_attn.norm.weight"), q.f32(q.dense(g("ssm_norm.weight")), hd))
			check(q.need(g("ssm_out.weight"), 0, H*valDim))
			hf(p("linear_attn.out_proj.weight"), q.f32(q.untileCols(q.dense(g("ssm_out.weight")), H, valDim, hd, nk, rep), H, valDim))
		} else {
			for _, n := range [][3]any{{"attn_q.weight", "self_attn.q_proj.weight", 2 * nh * ahd}, {"attn_k.weight", "self_attn.k_proj.weight", nkv * ahd},
				{"attn_v.weight", "self_attn.v_proj.weight", nkv * ahd}} {
				check(q.need(g(n[0].(string)), 0, n[2].(int)*H))
				hf(p(n[1].(string)), q.f32(q.dense(g(n[0].(string))), n[2].(int), H))
			}
			check(q.need(g("attn_output.weight"), 0, H*nh*ahd))
			hf(p("self_attn.o_proj.weight"), q.f32(q.dense(g("attn_output.weight")), H, nh*ahd))
			for _, n := range [][2]string{{"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"}} {
				check(q.need(g(n[0]), 0, ahd))
				hf(p(n[1]), q.f32(q.minusOne(q.dense(g(n[0]))), ahd))
			}
			if ih > 0 {
				check(q.need(g("indexer.q_proj.weight"), 0, ih*ihd*H))
				check(q.need(g("indexer.k_proj.weight"), 0, ihd*H))
				hf(p("self_attn.indexer.index_qk_proj.weight"), q.f32(q.concat(q.dense(g("indexer.q_proj.weight")), q.dense(g("indexer.k_proj.weight"))), (ih+1)*ihd, H))
				for _, n := range [][2]string{{"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"}, {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"}} {
					check(q.need(g(n[0]), 0, ihd))
					hf(p(n[1]), q.f32(q.minusOne(q.dense(g(n[0]))), ihd))
				}
			}
		}
		check(q.need(g("ffn_gate_inp.weight"), 0, E*H))
		hf(p("mlp.gate.weight"), q.f32(q.dense(g("ffn_gate_inp.weight")), E, H))
		if sff > 0 {
			for _, n := range [][3]any{{"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", [2]int{sff, H}},
				{"ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", [2]int{sff, H}},
				{"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", [2]int{H, sff}}} {
				d := n[2].([2]int)
				check(q.need(g(n[0].(string)), 0, d[0]*d[1]))
				hf(p(n[1].(string)), q.f32(q.dense(g(n[0].(string))), d[0], d[1]))
			}
			check(q.need(g("ffn_gate_inp_shexp.weight"), 0, H))
			hf(p("mlp.shared_expert_gate.weight"), q.f32(q.dense(g("ffn_gate_inp_shexp.weight")), 1, H))
		}
		for e := 0; e < E && tiered; e++ {
			_, err := q.Expert(l, e)
			check(err)
		}
		for _, proj := range []string{"gate", "up", "down"} {
			if name := g("ffn_" + proj + "_exps.weight"); !tiered {
				check(q.need(name, 0, E*H*int(c.RoutedExpertFF)))
				q.tensors[name] = q.stored(name)
			}
		}
	}
	mixer(qwen4ExpPrefix+"hyper_connection_mixer", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false)
	check(q.need("token_embd.weight", 0, H*int(c.VocabularySize)))
	hf("token_embd.weight", q.tokenEmbd)
	if _, split := q.main.Tensors()["output_inv_perm"]; split {
		check(q.need("output_inv_perm", 26, int(c.VocabularySize)))
		hf("output.weight", q.output)
	} else {
		check(q.need("output.weight", 0, H*int(c.VocabularySize)))
		hf("output.weight", q.stored("output.weight"))
	}
	if len(errs) > 0 {
		return fmt.Errorf("qwen4exp: %s", strings.Join(errs, "; "))
	}
	return nil
}

// need checks that the first file holds tensor name with n values, of ggml type typ unless typ is 0 (any type), and that
// a folded weight's input width is a whole number of its blocks and has a sign vector.
func (q *Qwen4Exp) need(name string, typ uint32, n int) error {
	t, ok := q.main.Tensors()[name]
	if !ok {
		return fmt.Errorf("%s is missing", name)
	}
	if typ != 0 && t.Type != typ {
		return fmt.Errorf("%s has ggml type %d, want %d", name, t.Type, typ)
	}
	if m := elems(t.Dims); m != n {
		return fmt.Errorf("%s holds %d values, want %d", name, m, n)
	}
	if q.rot != nil && q.rot.Folded[name] {
		w, b := intconv.To[int](t.Dims[0]), q.rot.Blocks[name]
		if b <= 0 || w%b != 0 || len(q.rot.Signs[w]) != w {
			return fmt.Errorf("%s is folded with block %d over a width of %d without a fitting sign vector", name, b, w)
		}
	}
	return nil
}

// elems is the number of values of a tensor of dims.
func elems(dims []uint64) int {
	n := 1
	for _, d := range dims {
		n *= intconv.To[int](d)
	}
	return n
}

// stored serves tensor name of the file as it is.
func (q *Qwen4Exp) stored(name string) func() (formats.TensorInfo, error) {
	return func() (formats.TensorInfo, error) {
		if q.rot != nil && q.rot.Folded[name] {
			return formats.TensorInfo{}, fmt.Errorf("a folded %s is not supported", name)
		}
		return formats.TensorInfo(q.main.Tensors()[name]), nil
	}
}

// dense loads tensor name of the first file as fp32 in its stored layout, the Hadamard fold undone.
func (q *Qwen4Exp) dense(name string) func() ([]float32, error) {
	return func() ([]float32, error) {
		t := q.main.Tensors()[name]
		out := make([]float32, elems(t.Dims))
		if err := formats.DequantizeTensor(formats.TensorInfo(t), formats.Float32SliceToBytes(out)); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if q.rot != nil && q.rot.Folded[name] {
			w := intconv.To[int](t.Dims[0])
			unfoldRows(out, w, q.rot.Blocks[name], q.rot.Signs[w])
		}
		return out, nil
	}
}

// unfoldRows undoes the Hadamard fold of a matrix of rows cols wide: W = W_f H D, so each row is transformed by the
// normalized block Hadamard transform (its own inverse) and then multiplied by the signs.
func unfoldRows(v []float32, cols, block int, signs []float32) {
	scale := float32(1 / math.Sqrt(float64(block)))
	for r := 0; r < len(v)/cols; r++ {
		row := v[r*cols : (r+1)*cols]
		for b := 0; b < cols; b += block {
			fwht(row[b : b+block])
		}
		for i := range row {
			row[i] *= scale * signs[i]
		}
	}
}

// fwht is the unnormalized fast Walsh-Hadamard transform (Sylvester order) of x in place; len(x) is a power of two.
func fwht(x []float32) {
	for h := 1; h < len(x); h *= 2 {
		for i := 0; i < len(x); i += 2 * h {
			for j := i; j < i+h; j++ {
				a, b := x[j], x[j+h]
				x[j], x[j+h] = a+b, a-b
			}
		}
	}
}

// f32 makes a loader an fp32 tensor of dims.
func (q *Qwen4Exp) f32(load func() ([]float32, error), dims ...int) func() (formats.TensorInfo, error) {
	return func() (formats.TensorInfo, error) {
		v, err := load()
		if err != nil {
			return formats.TensorInfo{}, err
		}
		d := make([]uint64, len(dims))
		for i, x := range dims {
			d[i] = intconv.To[uint64](x)
		}
		if elems(d) != len(v) {
			return formats.TensorInfo{}, fmt.Errorf("%d values for dims %v", len(v), dims)
		}
		b := formats.Float32SliceToBytes(v)
		return formats.TensorInfo{Dims: d, Type: 0, Data: b, SizeInBytes: uint64(len(b))}, nil
	}
}

// minusOne undoes the conversion's +1 on a zero-centred gamma.
func (q *Qwen4Exp) minusOne(load func() ([]float32, error)) func() ([]float32, error) {
	return func() ([]float32, error) {
		v, err := load()
		for i := range v {
			v[i]--
		}
		return v, err
	}
}

// aLog undoes the conversion's A = -exp(A_log).
func (q *Qwen4Exp) aLog(load func() ([]float32, error)) func() ([]float32, error) {
	return func() ([]float32, error) {
		v, err := load()
		for i := range v {
			v[i] = float32(math.Log(-float64(v[i])))
		}
		return v, err
	}
}

// rows keeps rows [lo, hi) of a matrix cols wide.
func (q *Qwen4Exp) rows(load func() ([]float32, error), cols, lo, hi int) func() ([]float32, error) {
	return func() ([]float32, error) {
		v, err := load()
		if err != nil {
			return nil, err
		}
		return v[lo*cols : hi*cols], nil
	}
}

// concat stacks the rows of b under those of a.
func (q *Qwen4Exp) concat(a, b func() ([]float32, error)) func() ([]float32, error) {
	return func() ([]float32, error) {
		x, err := a()
		if err != nil {
			return nil, err
		}
		y, err := b()
		return append(x, y...), err
	}
}

// untile moves the nk*rep value-head blocks of headRows rows (cols wide), starting at row off, from the tiled order the
// conversion wrote (block j*nk+kh) back to the grouped order of the checkpoint (block kh*rep+j).
func (q *Qwen4Exp) untile(load func() ([]float32, error), cols, headRows, off, nk, rep int) func() ([]float32, error) {
	return func() ([]float32, error) {
		v, err := load()
		if err != nil {
			return nil, err
		}
		blk, base := headRows*cols, off*cols
		src := append([]float32(nil), v[base:base+nk*rep*blk]...)
		for kh := 0; kh < nk; kh++ {
			for j := 0; j < rep; j++ {
				copy(v[base+(kh*rep+j)*blk:base+(kh*rep+j+1)*blk], src[(j*nk+kh)*blk:(j*nk+kh+1)*blk])
			}
		}
		return v, nil
	}
}

// untileCols is untile along the columns of a matrix rows x cols, heads of headCols columns.
func (q *Qwen4Exp) untileCols(load func() ([]float32, error), rows, cols, headCols, nk, rep int) func() ([]float32, error) {
	return func() ([]float32, error) {
		v, err := load()
		if err != nil {
			return nil, err
		}
		tmp := make([]float32, cols)
		for r := 0; r < rows; r++ {
			row := v[r*cols : (r+1)*cols]
			copy(tmp, row)
			for kh := 0; kh < nk; kh++ {
				for j := 0; j < rep; j++ {
					copy(row[(kh*rep+j)*headCols:(kh*rep+j+1)*headCols], tmp[(j*nk+kh)*headCols:(j*nk+kh+1)*headCols])
				}
			}
		}
		return v, nil
	}
}

// pleTable registers the n-gram table of a per-layer embedding under prefix p: its hash constants as int64 tensors, a
// unit scale and the table itself as one shard in its stored type.
func (q *Qwen4Exp) pleTable(p string) error {
	a := qwen4ExpArch + ".ple."
	for _, k := range [][2]string{{"layer_multipliers", "layer_multipliers"}, {"head_vocab_sizes", "ngram_heads_vocab_sizes"}, {"head_offsets", "ngram_heads_offsets"}} {
		v, err := metadataInt64s(q.main, a+k[0])
		if err != nil {
			return err
		}
		b := make([]byte, 8*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint64(b[8*i:], uint64(x))
		}
		q.tensors[p+k[1]] = func() (formats.TensorInfo, error) {
			return formats.TensorInfo{Dims: []uint64{uint64(len(v))}, Type: 28, Data: b, SizeInBytes: uint64(len(b))}, nil
		}
	}
	one := formats.Float32SliceToBytes([]float32{1})
	q.tensors[p+"ngram_embedding.weight_scale"] = func() (formats.TensorInfo, error) {
		return formats.TensorInfo{Dims: []uint64{1}, Type: 0, Data: one, SizeInBytes: 4}, nil
	}
	t, ok := q.main.Tensors()["per_layer_token_embd.weight"]
	if !ok || len(t.Dims) != 2 {
		return fmt.Errorf("the checkpoint holds no per_layer_token_embd.weight matrix")
	}
	q.tensors[p+"ngram_embedding.shard_0.weight"] = func() (formats.TensorInfo, error) {
		return formats.TensorInfo{Dims: []uint64{t.Dims[1], t.Dims[0]}, Type: t.Type, Data: t.Data, SizeInBytes: t.SizeInBytes}, nil
	}
	return nil
}

// metadataInt64s reads an integer array of the metadata at full 64-bit width.
func metadataInt64s(r *Reader, key string) ([]int64, error) {
	m, ok := r.Metadata()[key]
	arr, isArr := m.Value.([]any)
	if !ok || !isArr {
		return nil, fmt.Errorf("%s is missing", key)
	}
	out := make([]int64, len(arr))
	for i, x := range arr {
		switch v := x.(type) {
		case int64:
			out[i] = v
		case uint64:
			out[i] = intconv.Wrap[int64](v)
		case int32:
			out[i] = int64(v)
		case uint32:
			out[i] = int64(v)
		default:
			return nil, fmt.Errorf("%s entry %d is a %T", key, i, x)
		}
	}
	return out, nil
}

// tokenEmbd is token_embd.weight as stored, or repacked exactly from U27_1 to Q8_0.
func (q *Qwen4Exp) tokenEmbd() (formats.TensorInfo, error) {
	t, err := q.stored("token_embd.weight")()
	if err != nil || t.Type != formats.GGML_TYPE_U27_1 {
		return t, err
	}
	out := make([]byte, len(t.Data)/80*4*34)
	if err := formats.RepackUToQ8_0Bytes(t.Type, t.Data, out); err != nil {
		return formats.TensorInfo{}, err
	}
	return formats.TensorInfo{Dims: t.Dims, Type: 8, Data: out, SizeInBytes: uint64(len(out))}, nil
}

// output is output.weight as Q8_0 in vocabulary order: row v of the head is row output_inv_perm[v] of
// [output_hi | output_lo], each repacked exactly from its U81_1 / U27_1 blocks.
func (q *Qwen4Exp) output() (formats.TensorInfo, error) {
	ts := q.main.Tensors()
	hi, lo, perm := ts["output_hi.weight"], ts["output_lo.weight"], ts["output_inv_perm"]
	H, V := int(q.cfg.EmbeddingDim), int(q.cfg.VocabularySize)
	rowQ8 := H / 32 * 34
	var stacked []byte
	for _, t := range []TensorInfo{hi, lo} {
		if len(t.Dims) != 2 || intconv.To[int](t.Dims[0]) != H || (q.rot != nil && q.rot.Folded[t.Name]) {
			return formats.TensorInfo{}, fmt.Errorf("%s is not an unfolded [%d, rows] matrix", t.Name, H)
		}
		b := make([]byte, intconv.To[int](t.Dims[1])*rowQ8)
		if err := formats.RepackUToQ8_0Bytes(t.Type, t.Data, b); err != nil {
			return formats.TensorInfo{}, fmt.Errorf("%s: %w", t.Name, err)
		}
		stacked = append(stacked, b...)
	}
	if len(stacked) != V*rowQ8 {
		return formats.TensorInfo{}, fmt.Errorf("output_hi and output_lo hold %d rows, the vocabulary has %d", len(stacked)/rowQ8, V)
	}
	out := make([]byte, V*rowQ8)
	for v := 0; v < V; v++ {
		r := int(int32(binary.LittleEndian.Uint32(perm.Data[4*v:])))
		if r < 0 || r >= V {
			return formats.TensorInfo{}, fmt.Errorf("output_inv_perm[%d] = %d is outside the vocabulary", v, r)
		}
		copy(out[v*rowQ8:(v+1)*rowQ8], stacked[r*rowQ8:(r+1)*rowQ8])
	}
	return formats.TensorInfo{Dims: []uint64{intconv.To[uint64](H), intconv.To[uint64](V)}, Type: 8, Data: out, SizeInBytes: uint64(len(out))}, nil
}
