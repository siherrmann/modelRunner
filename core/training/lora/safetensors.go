package lora

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// An adapter file is the format shared with the model runner (gpuer/core/learn/adapter):
// a safetensors container with float32 tensors named by the base GGUF tensor,
//
//	blk.3.attn_q.lora_A   [rank, in]
//	blk.3.attn_q.lora_B   [out, rank]
//
// and a metadata block with rank, alpha, architecture and the training step, which Load uses to
// rebuild the adapter without being told its config.

// Meta is the free-form metadata stored beside the tensors.
type Meta map[string]string

// File returns the adapter in the shared file representation. extra is merged into the
// metadata (base model name, training step, eval scores, ...).
func (a *Adapter) File(extra Meta) *adapter.File {
	f := &adapter.File{
		Meta: map[string]string{
			"rank":  strconv.Itoa(a.Cfg.Rank),
			"alpha": strconv.FormatFloat(float64(a.Cfg.scale())*float64(a.Cfg.Rank), 'g', -1, 32),
		},
		Tensors: map[string]*adapter.Tensor{},
	}
	for k, v := range extra {
		f.Meta[k] = v
	}
	for _, p := range a.Params() {
		f.Tensors[p.Name] = &adapter.Tensor{Shape: append([]int(nil), p.W.Shape...), Data: append([]float32(nil), p.W.Host()...)}
	}
	return f
}

// Save writes the adapter atomically.
func (a *Adapter) Save(path string, extra Meta) error {
	return adapter.Write(path, a.File(extra))
}

// Load rebuilds an adapter from file and attaches it to m.
func Load(m *arch.Model, path string) (*Adapter, Meta, error) {
	f, err := adapter.Read(path)
	if err != nil {
		return nil, nil, err
	}
	rank := f.Rank()
	if rank <= 0 {
		return nil, nil, fmt.Errorf("lora: %s has no valid rank", path)
	}
	cfg := Config{Rank: rank, Alpha: float32(f.Alpha())}
	ad := &Adapter{Cfg: cfg}
	used := 0
	for _, l := range m.Linears {
		base := strings.TrimSuffix(l.Name, ".weight")
		ta, tb := f.Tensors[base+".lora_A"], f.Tensors[base+".lora_B"]
		if ta == nil {
			continue
		}
		if tb == nil {
			return nil, nil, fmt.Errorf("lora: %s has %s.lora_A but no lora_B", path, base)
		}
		if len(ta.Shape) != 2 || ta.Shape[0] != rank || ta.Shape[1] != l.W.In() {
			return nil, nil, fmt.Errorf("lora: tensor %q has shape %v, want [%d %d] (wrong base model?)", base+".lora_A", ta.Shape, rank, l.W.In())
		}
		if len(tb.Shape) != 2 || tb.Shape[0] != l.W.Out() || tb.Shape[1] != rank {
			return nil, nil, fmt.Errorf("lora: tensor %q has shape %v, want [%d %d] (wrong base model?)", base+".lora_B", tb.Shape, l.W.Out(), rank)
		}
		lo := &ops.LoRA{
			A:       &ops.Param{Name: base + ".lora_A", W: tensor.FromData(append([]float32(nil), ta.Data...), ta.Shape...), Trainable: true},
			B:       &ops.Param{Name: base + ".lora_B", W: tensor.FromData(append([]float32(nil), tb.Data...), tb.Shape...), Trainable: true},
			Scale:   cfg.scale(),
			Enabled: true,
		}
		l.LoRA = lo
		ad.Pairs = append(ad.Pairs, &Pair{Target: l.Name, Layer: lo})
		cfg.Targets = append(cfg.Targets, base)
		used += 2
	}
	if len(ad.Pairs) == 0 {
		return nil, nil, fmt.Errorf("lora: %s contains no tensor that matches this model", path)
	}
	// every tensor in the file must have been consumed: a stray one means a different base
	if used != len(f.Tensors) {
		return nil, nil, fmt.Errorf("lora: %s has %d tensors but only %d matched this model", path, len(f.Tensors), used)
	}
	ad.Cfg = cfg
	meta := Meta{}
	for k, v := range f.Meta {
		meta[k] = v
	}
	return ad, meta, nil
}
