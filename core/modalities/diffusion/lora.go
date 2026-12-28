package diffusion

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// LoRA support for SD 1.5.
//
// Design: a LoRA adapter is merged into the model weights once, when it is
// applied, with W <- W + scale * (up x down) done as one GPU GEMM per adapted
// weight (alpha/beta accumulation straight into the resident fp32 weight
// buffer). Nothing is computed per denoising step, so the compiled U-Net/CLIP
// programs run unchanged -- they only have to be rebuilt after a merge, because
// the graph packs the weights into its own pool. The adapter tensors are read
// once and kept on the host as plain data; the host never does any math.
//
// Removing or replacing an adapter restores the exact original bytes: the
// weight loader still holds the host copy of every tensor it uploaded, and
// restoring is a plain host-to-device copy of that copy (no subtraction, so no
// rounding drift). Changing the scale is "remove, then apply at the new scale".
// An adapter whose effective scale is 0 changes nothing and is skipped, so a
// scale of 0 reproduces the unadapted model bit for bit.
//
// Supported adapters: kohya names (lora_unet_*, lora_te_* with lora_down /
// lora_up / alpha) and diffusers/peft names (unet.*, text_encoder.* with
// lora_A / lora_B), targeting linear and conv weights of the UNet and the
// attention/MLP projections of the CLIP text encoder. Scale is alpha/rank when
// the file carries an alpha, 1 otherwise, times the user multiplier.

// LoRALayer stores low-rank adaptation matrices A (down) and B (up) of one
// adapted module.
type LoRALayer struct {
	// Name is the canonical module path ("unet.down_blocks.0.resnets.0.conv1").
	Name string
	// DownWeights is A, rank x DimIn (convs flattened over in x kh x kw).
	DownWeights []float32
	// UpWeights is B, DimOut x rank.
	UpWeights []float32
	// Rank, DimIn and DimOut are known when the adapter file reports tensor
	// shapes; 0 means "derive from the base weight when applying".
	Rank   int
	DimIn  int
	DimOut int
	// Alpha is the scale numerator: the file's alpha tensor when it has one, the
	// manager's default otherwise. 0 means "equal to the rank" (scale 1).
	Alpha float32
}

// appliedLoRA remembers a merged weight so it can be restored.
type appliedLoRA struct {
	wm   *core.WeightManager
	name string
	dev  backend.DevicePtr
	drv  backend.GPUDriver
}

// LoRAManager manages loaded LoRA adapters and their merging into the model.
type LoRAManager struct {
	Layers map[string]*LoRALayer
	// Alpha is the default scale numerator for adapters without alpha tensors;
	// 0 means the rank, i.e. scale 1.
	Alpha float32
	// Multiplier is the user scale applied on top of alpha/rank.
	Multiplier float32
	mu         sync.RWMutex
	applied    []appliedLoRA
	unet       *UNetDenoisingRunner
	clip       *CLIPTextEncoder
}

// NewLoRAManager returns an empty manager with the given default alpha (0 = the
// adapter rank) and user scale.
func NewLoRAManager(alpha, multiplier float32) *LoRAManager {
	return &LoRAManager{
		Layers:     make(map[string]*LoRALayer),
		Alpha:      alpha,
		Multiplier: multiplier,
	}
}

// LoadLoRAFile reads an adapter from a .safetensors or GGUF file.
func (m *LoRAManager) LoadLoRAFile(path string) error {
	if strings.HasSuffix(path, ".safetensors") {
		reader, err := safetensors.ParseFileWithDirectDisk(path, false)
		if err != nil {
			return fmt.Errorf("failed to parse LoRA Safetensors file %s: %w", path, err)
		}
		defer reader.Close()
		return m.LoadFromProvider(reader)
	}

	reader, err := gguf.ParseFileWithDirectDisk(path, false)
	if err != nil {
		return fmt.Errorf("failed to parse LoRA GGUF file %s: %w", path, err)
	}
	defer reader.Close()
	return m.LoadFromProvider(reader)
}

// LoadFromGGUF reads an adapter from an open GGUF reader.
func (m *LoRAManager) LoadFromGGUF(reader *gguf.Reader) error {
	return m.LoadFromProvider(reader)
}

// LoadFromProvider collects the down/up(/alpha) tensors of every adapted
// module. The tensor data is copied, so the provider can be closed afterwards.
// Tensors that are not LoRA tensors are ignored; a module with only one half
// of its pair is skipped.
func (m *LoRAManager) LoadFromProvider(provider core.TensorFloat32Provider) error {
	if provider == nil || len(provider.TensorNames()) == 0 {
		return fmt.Errorf("provider is nil or empty")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	type origNames struct{ down, up, alpha string }
	found := map[string]*origNames{}
	var order []string
	for _, tName := range provider.TensorNames() {
		k, ok := parseLoRAKey(tName)
		if !ok {
			continue
		}
		o := found[k.Module]
		if o == nil {
			o = &origNames{}
			found[k.Module] = o
			order = append(order, k.Module)
		}
		switch k.Kind {
		case "down":
			o.down = tName
		case "up":
			o.up = tName
		case "alpha":
			o.alpha = tName
		}
	}

	for _, module := range order {
		o := found[module]
		if o.down == "" || o.up == "" {
			continue
		}
		down, err := provider.GetTensorFloat32(o.down)
		if err != nil || len(down) == 0 {
			continue
		}
		up, err := provider.GetTensorFloat32(o.up)
		if err != nil || len(up) == 0 {
			continue
		}
		layer := &LoRALayer{Name: module, DownWeights: down, UpWeights: up, Alpha: m.Alpha}
		if o.alpha != "" {
			if a, err := provider.GetTensorFloat32(o.alpha); err == nil && len(a) == 1 {
				layer.Alpha = a[0]
			}
		}
		dd, okD := tensorDims(provider, o.down)
		ud, okU := tensorDims(provider, o.up)
		if okD && okU && len(dd) >= 2 && len(ud) >= 2 {
			if dd[0] != ud[1] {
				return fmt.Errorf("LoRA module %q: down tensor %q has rank %d but up tensor %q has rank %d", module, o.down, dd[0], o.up, ud[1])
			}
			layer.Rank = dd[0]
			layer.DimOut = ud[0]
			layer.DimIn = len(down) / dd[0]
		}
		m.Layers[module] = layer
	}
	return nil
}

// loraScale is the factor applied to up x down: alpha/rank (1 when alpha is 0)
// times the user multiplier.
func loraScale(alpha float32, rank int, multiplier float32) float32 {
	s := float32(1)
	if alpha != 0 && rank > 0 {
		s = alpha / float32(rank)
	}
	return s * multiplier
}

// loraPlan is one resolved, validated merge.
type loraPlan struct {
	wm       *core.WeightManager
	driver   backend.GPUDriver
	engine   backend.MathEngine
	stream   backend.Stream
	name     string
	layer    *LoRALayer
	rank     int
	dimIn    int
	dimOut   int
	scale    float32
	baseSize int
}

// plan resolves every layer to its target tensor and validates the shapes, so
// that Apply fails before anything is modified.
func (m *LoRAManager) plan(unet *UNetDenoisingRunner, clip *CLIPTextEncoder) ([]loraPlan, error) {
	var plans []loraPlan
	names := make([]string, 0, len(m.Layers))
	for n := range m.Layers {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, module := range names {
		layer := m.Layers[module]
		part, cands, err := loraTargets(module)
		if err != nil {
			return nil, err
		}
		var (
			wm     *core.WeightManager
			driver backend.GPUDriver
			engine backend.MathEngine
			stream backend.Stream
		)
		switch part {
		case "unet":
			if unet == nil || unet.Weights == nil {
				return nil, fmt.Errorf("LoRA module %q targets the UNet but no UNet is available", module)
			}
			wm, driver, engine, stream = unet.Weights, unet.Driver, unet.Engine, unet.Stream
		case "text_encoder":
			if clip == nil || clip.Weights == nil {
				return nil, fmt.Errorf("LoRA module %q targets the text encoder but no CLIP encoder is available", module)
			}
			wm, driver, engine, stream = clip.Weights, clip.Driver, clip.Engine, clip.Stream
		}
		if driver == nil || engine == nil {
			return nil, fmt.Errorf("LoRA module %q: no GPU driver/engine to merge on", module)
		}
		target := ""
		for _, c := range cands {
			if wm.HasWeight(c) {
				target = c
				break
			}
		}
		if target == "" {
			return nil, fmt.Errorf("LoRA module %q maps to tensor %q, which is not in the model (is this adapter for another architecture?)", module, cands[0])
		}
		base, err := wm.GetTensor(target)
		if err != nil {
			return nil, fmt.Errorf("LoRA module %q: %w", module, err)
		}
		rank := layer.Rank
		if rank <= 0 {
			rank = inferLoRARank(len(layer.DownWeights), len(layer.UpWeights), len(base))
		}
		if rank <= 0 || len(layer.DownWeights)%rank != 0 || len(layer.UpWeights)%rank != 0 {
			return nil, fmt.Errorf("LoRA module %q: down (%d values) and up (%d values) do not fit tensor %q (%d values)",
				module, len(layer.DownWeights), len(layer.UpWeights), target, len(base))
		}
		dimIn, dimOut := len(layer.DownWeights)/rank, len(layer.UpWeights)/rank
		if dimIn*dimOut != len(base) {
			return nil, fmt.Errorf("LoRA module %q: update %dx%d (rank %d) does not match tensor %q with %d values",
				module, dimOut, dimIn, rank, target, len(base))
		}
		plans = append(plans, loraPlan{
			wm: wm, driver: driver, engine: engine, stream: stream, name: target, layer: layer,
			rank: rank, dimIn: dimIn, dimOut: dimOut, baseSize: len(base),
			scale: loraScale(layer.Alpha, rank, m.Multiplier),
		})
	}
	return plans, nil
}

// Apply merges every loaded layer, scaled by Multiplier, into the weights of
// unet and (for text-encoder layers) clip, on the GPU. An adapter that is
// already applied is removed first, so Apply is also how the scale or the
// adapter is changed. The compiled programs of both models are released and
// rebuilt on their next use.
func (m *LoRAManager) Apply(unet *UNetDenoisingRunner, clip *CLIPTextEncoder) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.Layers) == 0 {
		return fmt.Errorf("no LoRA layers loaded")
	}
	if err := m.removeLocked(); err != nil {
		return err
	}
	plans, err := m.plan(unet, clip)
	if err != nil {
		return err
	}
	m.unet, m.clip = unet, clip
	for _, p := range plans {
		if p.scale == 0 {
			continue
		}
		dW := p.wm.GetGPUWeight(p.name)
		if dW == nil {
			_ = m.removeLocked()
			return fmt.Errorf("LoRA: could not load tensor %q onto the device", p.name)
		}
		m.applied = append(m.applied, appliedLoRA{wm: p.wm, name: p.name, dev: dW, drv: p.driver})
		if err := mergeLoRADelta(p.driver, p.engine, p.stream, dW, p.layer.DownWeights, p.layer.UpWeights, p.rank, p.dimIn, p.dimOut, p.scale); err != nil {
			_ = m.removeLocked()
			return fmt.Errorf("LoRA merge into %q: %w", p.name, err)
		}
	}
	m.invalidate()
	return nil
}

// Remove restores the original weights. It is a no-op when nothing is applied.
func (m *LoRAManager) Remove() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.removeLocked()
}

// Applied reports whether the adapter is currently merged into a model.
func (m *LoRAManager) Applied() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.applied) > 0
}

func (m *LoRAManager) removeLocked() error {
	var firstErr error
	for _, a := range m.applied {
		orig, err := a.wm.GetTensor(a.name)
		if err == nil {
			err = a.drv.MemcpyH2D(a.dev, core.Float32ToBytes(orig))
		}
		if err != nil && firstErr == nil {
			firstErr = fmt.Errorf("LoRA restore of %q: %w", a.name, err)
		}
	}
	touched := len(m.applied) > 0
	m.applied = nil
	if touched {
		m.invalidate()
	}
	return firstErr
}

// invalidate drops the compiled programs that packed the merged weights.
func (m *LoRAManager) invalidate() {
	if m.unet != nil {
		m.unet.ReleaseCompiled()
	}
	if m.clip != nil {
		m.clip.ReleaseCompiled()
	}
}

// mergeLoRADelta adds scale * (up x down) to the fp32 weight dW in place on the
// device: up is dimOut x rank, down is rank x dimIn, dW is dimOut x dimIn, all
// row-major. It is one GEMM with alpha=scale, beta=1.
func mergeLoRADelta(drv backend.GPUDriver, eng backend.MathEngine, stream backend.Stream,
	dW backend.DevicePtr, down, up []float32, rank, dimIn, dimOut int, scale float32) error {
	if drv == nil || eng == nil {
		return fmt.Errorf("no GPU driver/engine")
	}
	if rank <= 0 || dimIn <= 0 || dimOut <= 0 || len(down) != rank*dimIn || len(up) != dimOut*rank {
		return fmt.Errorf("bad LoRA shapes: rank %d, %dx%d, down %d values, up %d values", rank, dimOut, dimIn, len(down), len(up))
	}
	if int(dW.Size()/4) < dimOut*dimIn {
		return fmt.Errorf("weight buffer holds %d values, update needs %d", dW.Size()/4, dimOut*dimIn)
	}
	dDown, err := drv.Alloc(int64(len(down)) * 4)
	if err != nil {
		return fmt.Errorf("alloc down: %w", err)
	}
	defer func() { _ = drv.Free(dDown) }()
	dUp, err := drv.Alloc(int64(len(up)) * 4)
	if err != nil {
		return fmt.Errorf("alloc up: %w", err)
	}
	defer func() { _ = drv.Free(dUp) }()
	if err := drv.MemcpyH2D(dDown, core.Float32ToBytes(down)); err != nil {
		return fmt.Errorf("upload down: %w", err)
	}
	if err := drv.MemcpyH2D(dUp, core.Float32ToBytes(up)); err != nil {
		return fmt.Errorf("upload up: %w", err)
	}
	p := prog.NewPlan(eng, backend.DriverContext{Driver: drv, Stream: stream})
	p.Call("Gemm", false, false, dimOut, dimIn, rank, scale, dUp, rank, dDown, dimIn, float32(1), dW, dimIn, p.Stream())
	return p.RunOnce()
}

// inferLoRARank derives the adapter rank from flat tensor sizes. With down of
// shape rank x dimIn, up of shape dimOut x rank and a base weight of
// dimOut x dimIn values, len(down)*len(up) = rank^2 * len(base). It returns 0
// when no integer rank is consistent with the three sizes.
func inferLoRARank(downLen, upLen, baseLen int) int {
	if downLen <= 0 || upLen <= 0 || baseLen <= 0 {
		return 0
	}
	prod := int64(downLen) * int64(upLen)
	if prod%int64(baseLen) != 0 {
		return 0
	}
	sq := prod / int64(baseLen)
	r := int64(math.Round(math.Sqrt(float64(sq))))
	if r <= 0 || r*r != sq || downLen%int(r) != 0 || upLen%int(r) != 0 {
		return 0
	}
	return int(r)
}
