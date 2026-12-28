package tts

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/membytes"
)

const (
	HOST_COPY_MAX_FLOATS = 4096 // TODO: add info
)

// Weights holds every tensor of a Pocket TTS checkpoint as an fp32 device
// buffer, keyed by its safetensors name.
//
// Deliberately no quantization. The whole checkpoint is 219 MB in fp32 --
// small next to the LLM this is meant to run beside -- and the flow head
// runs six residual blocks per 80 ms of audio on tensors of width 512,
// where a dequantize step per GEMM would cost more than the bandwidth it
// saves. Quantizing the flow LM's own 6x1024 transformer is the one place
// that could pay; it is left for when there is a measurement saying so.
type Weights struct {
	drv     backend.GPUDriver
	tensors map[string]backend.DevicePtr
	shapes  map[string][]int64
	// host keeps a CPU copy of the small tensors that are inputs to
	// construction rather than to the forward pass -- the flow head's
	// timestep frequency table is the only one today. Bounded by
	// hostCopyMaxFloats so this never shadows a weight matrix.
	host map[string][]float32
}

// hostCopyMaxFloats bounds which tensors keep a host copy. 4096 floats is
// 16 KB: big enough for frequency tables, normalization statistics and
// bias vectors, far too small for any projection in this model.

// tensorPrefixes are the top-level names a Pocket TTS checkpoint must
// carry. Checked at load time so that pointing this at some other
// safetensors file fails with a clear message rather than with a nil
// weight buffer six layers into the first synthesis.
var tensorPrefixes = []string{"flow_lm.", "mimi."}

// TODO: add comment
func LoadWeights(drv backend.GPUDriver, path string, cfg Config) (*Weights, error) {
	return loadWeights(drv, path, cfg, false)
}

// TODO: add comment
func LoadWeightsWithEncoder(drv backend.GPUDriver, path string, cfg Config) (*Weights, error) {
	return loadWeights(drv, path, cfg, true)
}

func loadWeights(drv backend.GPUDriver, path string, cfg Config, withEncoder bool) (*Weights, error) {
	if drv == nil {
		return nil, fmt.Errorf("tts: LoadWeights needs a GPU driver")
	}
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("tts: model %q: %w", path, err)
	}
	r, err := safetensors.ParseFile(path)
	if err != nil {
		return nil, fmt.Errorf("tts: parsing %q: %w", path, err)
	}
	defer r.Close()

	names := r.TensorNames()
	if len(names) == 0 {
		return nil, fmt.Errorf("tts: %q contains no tensors", path)
	}
	for _, want := range tensorPrefixes {
		found := false
		for _, n := range names {
			if strings.HasPrefix(n, want) {
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Errorf("tts: %q has no %s* tensors -- is it a Pocket TTS checkpoint?", filepath.Base(path), want)
		}
	}

	w := &Weights{
		drv:     drv,
		tensors: make(map[string]backend.DevicePtr, len(names)),
		shapes:  make(map[string][]int64, len(names)),
		host:    make(map[string][]float32),
	}
	sort.Strings(names)
	for _, name := range names {
		if !withEncoder && isEncoderOnly(name) {
			continue
		}
		info, ok := r.GetTensorInfo(name)
		if !ok {
			w.Close()
			return nil, fmt.Errorf("tts: tensor %s vanished between listing and read", name)
		}
		vals, err := r.GetTensorFloat32(name)
		if err != nil {
			w.Close()
			return nil, fmt.Errorf("tts: reading %s: %w", name, err)
		}
		ptr, err := drv.Alloc(int64(len(vals)) * 4)
		if err != nil {
			w.Close()
			return nil, fmt.Errorf("tts: allocating %s (%d floats): %w", name, len(vals), err)
		}
		if err := drv.MemcpyH2D(ptr, f32Bytes(vals)); err != nil {
			_ = drv.Free(ptr)
			w.Close()
			return nil, fmt.Errorf("tts: uploading %s: %w", name, err)
		}
		w.tensors[name] = ptr
		if len(vals) <= HOST_COPY_MAX_FLOATS {
			w.host[name] = vals
		}
		dims := make([]int64, len(info.Dims))
		for i, d := range info.Dims {
			dims[i] = intconv.To[int64](d)
		}
		w.shapes[name] = dims
	}

	if err := w.validate(cfg); err != nil {
		w.Close()
		return nil, err
	}
	return w, nil
}

// TODO: add comment
func isEncoderOnly(name string) bool {
	return strings.HasPrefix(name, "mimi.encoder.") ||
		strings.HasPrefix(name, "mimi.encoder_transformer.") ||
		strings.HasPrefix(name, "mimi.downsample.")
}

// TODO: add comment
func (w *Weights) validate(cfg Config) error {
	type check struct {
		name string
		want []int64
	}
	checks := []check{
		{"flow_lm.conditioner.embed.weight", []int64{int64(cfg.VocabSize + 1), int64(cfg.DModel)}},
		{"flow_lm.input_linear.weight", []int64{int64(cfg.DModel), int64(cfg.LatentDim)}},
		{"flow_lm.out_norm.weight", []int64{int64(cfg.DModel)}},
		{"flow_lm.out_eos.weight", []int64{1, int64(cfg.DModel)}},
		{"flow_lm.bos_emb", []int64{int64(cfg.LatentDim)}},
		{"flow_lm.emb_mean", []int64{int64(cfg.LatentDim)}},
		{"flow_lm.emb_std", []int64{int64(cfg.LatentDim)}},
		{"flow_lm.flow_net.cond_embed.weight", []int64{int64(cfg.FlowDim), int64(cfg.DModel)}},
		{"flow_lm.flow_net.input_proj.weight", []int64{int64(cfg.FlowDim), int64(cfg.LatentDim)}},
		{"flow_lm.flow_net.final_layer.linear.weight", []int64{int64(cfg.LatentDim), int64(cfg.FlowDim)}},
		{"mimi.quantizer.output_proj.weight", []int64{int64(cfg.CodecDim), int64(cfg.LatentDim), 1}},
		{"mimi.upsample.convtr.convtr.weight", []int64{int64(cfg.CodecDim), 1, int64(2 * cfg.UpsampleStride)}},
	}
	for l := 0; l < cfg.NumLayers; l++ {
		p := fmt.Sprintf("flow_lm.transformer.layers.%d.", l)
		checks = append(checks,
			check{p + "self_attn.in_proj.weight", []int64{int64(3 * cfg.DModel), int64(cfg.DModel)}},
			check{p + "self_attn.out_proj.weight", []int64{int64(cfg.DModel), int64(cfg.DModel)}},
			check{p + "linear1.weight", []int64{int64(cfg.FFDim), int64(cfg.DModel)}},
			check{p + "linear2.weight", []int64{int64(cfg.DModel), int64(cfg.FFDim)}},
		)
	}
	for l := 0; l < cfg.MimiLayers; l++ {
		p := fmt.Sprintf("mimi.decoder_transformer.transformer.layers.%d.", l)
		checks = append(checks,
			check{p + "self_attn.in_proj.weight", []int64{int64(3 * cfg.MimiDModel), int64(cfg.MimiDModel)}},
			check{p + "layer_scale_1.scale", []int64{int64(cfg.MimiDModel)}},
		)
	}

	for _, c := range checks {
		got, ok := w.shapes[c.name]
		if !ok {
			return fmt.Errorf("tts: checkpoint is missing %s", c.name)
		}
		if len(got) != len(c.want) {
			return fmt.Errorf("tts: %s has shape %v, config implies %v", c.name, got, c.want)
		}
		for i := range got {
			if got[i] != c.want[i] {
				return fmt.Errorf("tts: %s has shape %v, config implies %v", c.name, got, c.want)
			}
		}
	}
	return nil
}

// TODO: add comment
func (w *Weights) Get(name string) backend.DevicePtr {
	if w == nil {
		return nil
	}
	return w.tensors[name]
}

// TODO: add comment
func (w *Weights) Require(name string) (backend.DevicePtr, error) {
	p := w.Get(name)
	if p == nil {
		return nil, fmt.Errorf("tts: checkpoint is missing %s", name)
	}
	return p, nil
}

// TODO: add comment
func (w *Weights) HostTensor(name string) ([]float32, error) {
	if w == nil {
		return nil, fmt.Errorf("tts: no weights loaded")
	}
	v, ok := w.host[name]
	if !ok {
		if w.Has(name) {
			return nil, fmt.Errorf("tts: %s has no host copy (larger than %d floats)", name, HOST_COPY_MAX_FLOATS)
		}
		return nil, fmt.Errorf("tts: checkpoint is missing %s", name)
	}
	return v, nil
}

// TODO: add comment
func (w *Weights) Shape(name string) []int64 {
	if w == nil {
		return nil
	}
	return w.shapes[name]
}

// TODO: add comment
func (w *Weights) Has(name string) bool { return w.Get(name) != nil }

// TODO: add comment
func (w *Weights) Names() []string {
	if w == nil {
		return nil
	}
	out := make([]string, 0, len(w.tensors))
	for n := range w.tensors {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// TODO: add comment
func (w *Weights) Close() {
	if w == nil || w.drv == nil {
		return
	}
	for _, p := range w.tensors {
		if p != nil {
			_ = w.drv.Free(p)
		}
	}
	w.tensors = nil
	w.shapes = nil
	w.host = nil
}

// TODO: add comment
func bytesToF32(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : i*4+4]))
	}
	return out
}

func f32Bytes(s []float32) []byte {
	return membytes.Of(s)
}
