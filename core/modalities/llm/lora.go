package llm

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/modelrunner/core/formats"
)

// Low-rank adapters (LoRA) in the compiled inference path.
//
// A model loaded with RunnerOptions.LoRARank = r has, next to every adapted projection
// y = W x, the branch y += B (A x) compiled into its programs (graph/blocks.AddLoRA): three
// ordinary program ops reading A [r,in] and B [out,r] from one persistent fp32 buffer, the
// LoRA pool. Installing, replacing or clearing an adapter only changes that buffer's contents:
//
//   - no program is recompiled and no ICB re-encoded, so a swap costs one upload;
//   - a cleared adapter is B == 0, which makes every branch an exact no-op;
//   - the alpha/rank scale is applied to B on the device after the upload (no host math);
//   - a model loaded without LoRA compiles to exactly the programs it always did.
//
// The adapters are produced by gpuer/trainer and exchanged in the lorafile format; the
// adapters package keeps their history so a caller can list and restore earlier ones.

// LoRARoles are the projections that can carry an adapter, named after their GGUF tensors.
var LoRARoles = []string{
	"attn_q", "attn_k", "attn_v", "attn_output",
	"ffn_gate", "ffn_up", "ffn_down",
	"attn_qkv", "attn_gate", "attn_qkv_gate", "ssm_out",
	"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
}

// loraSlotAlign keeps every matrix of the pool 256-byte aligned.
const loraSlotAlign = 64

// planLoRA assigns every adaptable projection of every layer a slot in the LoRA pool and
// returns the pool size in floats and the widest projection output (which sizes the delta
// scratch). Projections that do not exist in the checkpoint (shared-KV layers still have K/V
// tensors in the file; the delta-net layers have no attn_q) simply get no slot.
func planLoRA(ext formats.LayerWeightExtractor, cfg formats.ModelConfig, layouts []gkvcache.TransformerWeightsLayout, rank int, targets []string, minLayer int) (poolFloats uint64, maxOut int, err error) {
	if rank <= 0 {
		return 0, 0, nil
	}
	alloc := func(n int) uint64 {
		off := poolFloats
		poolFloats += (intconv.To[uint64](n) + loraSlotAlign - 1) / loraSlotAlign * loraSlotAlign
		return off
	}
	for i := range layouts {
		if i < minLayer {
			layouts[i].LoRARank = rank // the layout still carries the rank; no slots, so no branch
			continue
		}
		slots := map[string]gkvcache.LoRASlot{}
		for _, role := range LoRARoles {
			if !roleTargeted(role, targets) {
				continue
			}
			in, out, ok := adaptedShape(ext, cfg, i, role)
			if !ok {
				continue
			}
			slots[role] = gkvcache.LoRASlot{AOff: alloc(rank * in), BOff: alloc(out * rank), In: in, Out: out}
			if out > maxOut {
				maxOut = out
			}
		}
		layouts[i].LoRARank = rank
		layouts[i].LoRA = slots
	}
	if len(layouts) > 0 && maxOut == 0 {
		return 0, 0, fmt.Errorf("lora: none of the %d layers has an adaptable projection tensor (blk.N.attn_q.weight, ...)", len(layouts))
	}
	return poolFloats, maxOut, nil
}

// qwen4AdaptedTensors are the LoRARoles of Qwen 4 by the names of its checkpoint.
var qwen4AdaptedTensors = map[string]string{
	"attn_q": "self_attn.q_proj.weight", "attn_k": "self_attn.k_proj.weight", "attn_v": "self_attn.v_proj.weight", "attn_output": "self_attn.o_proj.weight",
	"attn_qkv": "linear_attn.in_proj_qkv.weight", "attn_gate": "linear_attn.in_proj_z.weight", "ssm_out": "linear_attn.out_proj.weight",
	"ffn_gate_shexp": "mlp.shared_expert.gate_proj.weight", "ffn_up_shexp": "mlp.shared_expert.up_proj.weight", "ffn_down_shexp": "mlp.shared_expert.down_proj.weight",
}

// adaptedShape is the input and output width of a projection of layer l, ok=false when the layer has none of that role.
func adaptedShape(ext formats.LayerWeightExtractor, cfg formats.ModelConfig, l int, role string) (in, out int, ok bool) {
	name := fmt.Sprintf("blk.%d.%s.weight", l, role)
	if cfg.Qwen4 != nil {
		name = qwen4LayerName(l, qwen4AdaptedTensors[role])
	}
	t, ok := ext.GetTensorInfo(name)
	if !ok || len(t.Dims) != 2 {
		return 0, 0, false
	}
	if cfg.Qwen4 != nil { // [out, in], as Hugging Face counts
		return intconv.To[int](t.Dims[1]), intconv.To[int](t.Dims[0]), true
	}
	return intconv.To[int](t.Dims[0]), intconv.To[int](t.Dims[1]), true
}

// inStoredOrder brings an adapter's A [rank, in] and B [out, rank] into the order the projection's weight is packed in: Qwen 4 stores its value
// heads reordered (qwen4Layout.go). The arguments are not changed.
func inStoredOrder(cfg formats.ModelConfig, role string, rank int, a, b []float32) (storedA, storedB []float32) {
	nk, hd := int(cfg.SSMGroupCount), int(cfg.SSMStateSize)
	if cfg.Qwen4 == nil || nk == 0 || cfg.SSMTimeStepRank == cfg.SSMGroupCount {
		return a, b
	}
	rep := int(cfg.SSMTimeStepRank) / nk
	switch role {
	case "attn_qkv":
		b = slices.Clone(b)
		qwen4PermuteHeadRows(b, rank, hd, 2*nk*hd, nk, rep)
	case "attn_gate":
		b = slices.Clone(b)
		qwen4PermuteHeadRows(b, rank, hd, 0, nk, rep)
	case "ssm_out":
		a = slices.Clone(a)
		qwen4PermuteHeadCols(a, rank, nk*rep*hd, hd, nk, rep)
	}
	return a, b
}

// loraInstalled remembers which B regions hold non-zero data, so the next install clears them.
type loraInstalled struct {
	off uint64 // float offset of a B matrix
	n   int    // floats
}

// LoRARank is the adapter rank this runner was loaded with (0: no LoRA support).
func (mr *ModelRunner) LoRARank() int { return mr.loraRank }

// ActiveAdapter is the id of the installed adapter, "" when none.
func (mr *ModelRunner) ActiveAdapter() string {
	mr.residencyMu.RLock()
	defer mr.residencyMu.RUnlock()
	return mr.adapterID
}

func loraFloatBytes(f []float32) []byte {
	return membytes.Of(f)
}

// zeroFloats writes n zero floats at float offset off of the pool, in bounded chunks.
func (mr *ModelRunner) loraZero(off uint64, n int) error {
	const chunk = 1 << 20 // floats
	zeros := make([]float32, min(n, chunk))
	for done := 0; done < n; done += chunk {
		c := min(chunk, n-done)
		dst := mr.loraPool.Offset(intconv.To[int64](off+uint64(done))*4, int64(c)*4)
		if err := mr.Gpuer.Driver.MemcpyH2D(dst, loraFloatBytes(zeros[:c])); err != nil {
			return err
		}
	}
	return nil
}

// SetAdapter installs f as the active adapter under id (the adapters package uses the
// checkpoint id). It waits for running generations to finish, replaces the previous adapter,
// and forgets cached prefixes: their KV was computed under the old weights. The adapter's rank
// must equal the rank the runner was loaded with.
func (mr *ModelRunner) SetAdapter(f *adapter.File, id string) error {
	if mr.loraRank <= 0 || mr.loraPool == nil {
		return fmt.Errorf("lora: this model was loaded without adapter support (set RunnerOptions.LoRARank)")
	}
	if f.Rank() != mr.loraRank {
		return fmt.Errorf("lora: adapter %q has rank %d, this runner was loaded with rank %d", id, f.Rank(), mr.loraRank)
	}
	pairs, err := f.Pairs()
	if err != nil {
		return err
	}
	type install struct {
		slot gkvcache.LoRASlot
		a, b []float32
	}
	cfg := mr.Extractor.GetModelConfig()
	var installs []install
	for _, p := range pairs {
		layer, role, ok := parseLoRABase(p.Base)
		if !ok || layer < 0 || layer >= len(mr.layouts) {
			return fmt.Errorf("lora: adapter tensor %q does not name a block of this model", p.Base)
		}
		slot, ok := mr.layouts[layer].LoRA[role]
		if !ok {
			return fmt.Errorf("lora: layer %d has no %s projection to adapt (adapter %q was trained for another model?)", layer, role, id)
		}
		if p.A.Shape[1] != slot.In || p.B.Shape[0] != slot.Out {
			return fmt.Errorf("lora: %s is [%d in, %d out] in the adapter but [%d in, %d out] in the model", p.Base, p.A.Shape[1], p.B.Shape[0], slot.In, slot.Out)
		}
		a, b := inStoredOrder(cfg, role, mr.loraRank, p.A.Data, p.B.Data)
		installs = append(installs, install{slot, a, b})
	}
	if len(installs) == 0 {
		return fmt.Errorf("lora: adapter %q contains no tensors", id)
	}

	mr.residencyMu.Lock()
	defer mr.residencyMu.Unlock()
	if mr.closed {
		return fmt.Errorf("lora: runner is closed")
	}
	drv := mr.Gpuer.Driver
	if err := drv.SynchronizeDevice(); err != nil {
		return err
	}
	if err := mr.clearLoRALocked(); err != nil {
		return err
	}
	stream, err := drv.CreateStream()
	if err != nil {
		return err
	}
	defer func() { _ = drv.DestroyStream(stream) }()
	ctx := backend.DriverContext{Driver: drv, Stream: stream}
	scale := f.Scale()
	scaleRec := backend.NewRec(mr.Gpuer.Engine, ctx) // B carries alpha/rank: all scalings are ONE compiled program
	for _, in := range installs {
		aN, bN := mr.loraRank*in.slot.In, in.slot.Out*mr.loraRank
		if err := drv.MemcpyH2D(mr.loraPool.Offset(intconv.To[int64](in.slot.AOff)*4, int64(aN)*4), loraFloatBytes(in.a)); err != nil {
			return err
		}
		bPtr := mr.loraPool.Offset(intconv.To[int64](in.slot.BOff)*4, int64(bN)*4)
		if err := drv.MemcpyH2D(bPtr, loraFloatBytes(in.b)); err != nil {
			return err
		}
		if scale != 1 {
			b := scaleRec.Ext(bPtr) // scaled on the device, in place
			scaleRec.Call("Scale", b, b, bN, scale)
		}
		mr.loraDirty = append(mr.loraDirty, loraInstalled{off: in.slot.BOff, n: bN})
	}
	if scaleRec.Len() > 0 {
		if err := scaleRec.RunOnce(nil); err != nil {
			return fmt.Errorf("lora: scaling B: %w", err)
		}
	}
	if err := drv.SynchronizeDevice(); err != nil {
		return err
	}
	mr.prefixKV.clear()
	mr.adapterID = id
	return nil
}

// ClearAdapter removes the active adapter: every branch becomes an exact no-op.
func (mr *ModelRunner) ClearAdapter() error {
	if mr.loraRank <= 0 || mr.loraPool == nil {
		return nil
	}
	mr.residencyMu.Lock()
	defer mr.residencyMu.Unlock()
	if mr.closed {
		return fmt.Errorf("lora: runner is closed")
	}
	if err := mr.Gpuer.Driver.SynchronizeDevice(); err != nil {
		return err
	}
	if err := mr.clearLoRALocked(); err != nil {
		return err
	}
	mr.prefixKV.clear()
	mr.adapterID = ""
	return nil
}

// clearLoRALocked zeroes every B region written by the previous adapter. Zero B is enough:
// the branch is B (A x). Caller holds residencyMu for writing.
func (mr *ModelRunner) clearLoRALocked() error {
	for _, d := range mr.loraDirty {
		if err := mr.loraZero(d.off, d.n); err != nil {
			return err
		}
	}
	mr.loraDirty = mr.loraDirty[:0]
	return nil
}

// parseLoRABase splits "blk.12.attn_q" into (12, "attn_q").
func parseLoRABase(base string) (layer int, role string, ok bool) {
	rest, found := strings.CutPrefix(base, "blk.")
	if !found {
		return 0, "", false
	}
	num, role, found := strings.Cut(rest, ".")
	if !found {
		return 0, "", false
	}
	n, err := strconv.Atoi(num)
	if err != nil {
		return 0, "", false
	}
	return n, role, true
}

// allocLoRAPool allocates the pool and zeroes it (zero B everywhere: an empty adapter).
func allocLoRAPool(drv backend.GPUDriver, floats uint64) (backend.DevicePtr, error) {
	if floats == 0 {
		return nil, nil
	}
	p, err := drv.Alloc(intconv.To[int64](floats) * 4)
	if err != nil {
		return nil, fmt.Errorf("lora: allocating the %d MB adapter pool: %w", floats*4>>20, err)
	}
	const chunk = 1 << 20
	zeros := make([]float32, min(intconv.To[int](floats), chunk))
	for done := uint64(0); done < floats; done += chunk {
		c := min(uint64(chunk), floats-done)
		if err := drv.MemcpyH2D(p.Offset(int64(done)*4, int64(c)*4), loraFloatBytes(zeros[:c])); err != nil {
			_ = drv.Free(p)
			return nil, err
		}
	}
	return p, nil
}

// roleTargeted reports that role carries the adapter branch under targets (empty: all roles).
func roleTargeted(role string, targets []string) bool {
	if len(targets) == 0 {
		return true
	}
	for _, t := range targets {
		if t != "" && strings.Contains(role, strings.TrimSpace(t)) {
			return true
		}
	}
	return false
}

// RolesOf lists the projection roles an adapter file covers, so a loader can compile the branch
// only where the adapter has weights.
func RolesOf(f *adapter.File) ([]string, error) {
	pairs, err := f.Pairs()
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	var roles []string
	for _, p := range pairs {
		if _, role, ok := parseLoRABase(p.Base); ok && !seen[role] {
			seen[role] = true
			roles = append(roles, role)
		}
	}
	sort.Strings(roles)
	return roles, nil
}

// MinLayerOf is the lowest layer an adapter file has weights for, so a loader can compile the
// branch only from there on (RunnerOptions.LoRAMinLayer).
func MinLayerOf(f *adapter.File) (int, error) {
	pairs, err := f.Pairs()
	if err != nil {
		return 0, err
	}
	min := -1
	for _, p := range pairs {
		if layer, _, ok := parseLoRABase(p.Base); ok && (min < 0 || layer < min) {
			min = layer
		}
	}
	return max(min, 0), nil
}
