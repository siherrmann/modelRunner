package core

import (
	"fmt"
	"strings"
	"sync"
	"unsafe"

	"github.com/siherrmann/modelrunner/model"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/core/membytes"
)

const (
	// OFFLOAD_RAM keeps the layers that do not fit on the device packed in host memory.
	OFFLOAD_RAM OffloadStorage = iota
	// OFFLOAD_DISK stages the layers that do not fit on the device in a scratch file that the system pages in,
	// so they cost neither device nor resident host memory.
	OFFLOAD_DISK
	// OFFLOAD_VRAM keeps every layer on the device.
	OFFLOAD_VRAM
)

// OffloadStorage specifies the cold weights offloading storage backend.
type OffloadStorage int

// String returns the name ParseOffloadStorage reads back.
func (s OffloadStorage) String() string {
	switch s {
	case OFFLOAD_VRAM:
		return "vram"
	case OFFLOAD_DISK:
		return "disk"
	case OFFLOAD_RAM:
		return "ram"
	default:
		return "ram"
	}
}

// ParseOffloadStorage reads the name of an offload storage, as the --offload flag spells it.
func ParseOffloadStorage(name string) (OffloadStorage, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "vram", "gpu":
		return OFFLOAD_VRAM, nil
	case "", "ram":
		return OFFLOAD_RAM, nil
	case "disk":
		return OFFLOAD_DISK, nil
	default:
		return OFFLOAD_RAM, fmt.Errorf("unknown offload storage mode: %q", name)
	}
}

// TODO: add comment
func Float32ToBytes(slice []float32) []byte {
	return membytes.Of(slice)
}

// TODO: add comment
func BytesToFloat32(b []byte) []float32 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4) // #nosec G103 -- the view covers whole floats inside b
}

// TensorFloat32Provider defines an interface for fetching float32 weight tensors.
type TensorFloat32Provider interface {
	HasTensor(name string) bool
	TensorNames() []string
	GetTensorFloat32(name string) ([]float32, error)
}

// BaseModelRunner handles shared GPU platform initialization, streams, and offload storage backends.
type BaseModelRunner struct {
	Platform gpuer.Platform
	Gpuer    *gpuer.Gpuer
	Offload  OffloadStorage
	Verbose  bool
}

// TODO: add comment
func NewBaseModelRunner(platform gpuer.Platform, offload OffloadStorage, verbose bool) (*BaseModelRunner, error) {
	gEngine, err := gpuer.New(platform)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize gpuer backend: %w", err)
	}

	return &BaseModelRunner{
		Platform: platform,
		Gpuer:    gEngine,
		Offload:  offload,
		Verbose:  verbose,
	}, nil
}

// TODO: add comment
func (r *BaseModelRunner) Close() error {
	if r.Gpuer != nil && r.Gpuer.Driver != nil {
		return r.Gpuer.Driver.SynchronizeDevice()
	}
	return nil
}

// TODO: add comment
func (r *BaseModelRunner) Sync() error {
	if r.Gpuer != nil && r.Gpuer.Driver != nil {
		return r.Gpuer.Driver.SynchronizeDevice()
	}
	return nil
}

// TODO: add comment
func (r *BaseModelRunner) CreateDeviceBuffer(size int64) (backend.DevicePtr, error) {
	if r.Gpuer == nil || r.Gpuer.Driver == nil {
		return nil, fmt.Errorf("gpuer driver uninitialized")
	}
	return r.Gpuer.Driver.Alloc(size)
}

// ModelLoader / WeightManager handles thread-safe CPU & GPU model weight resolution, slice caching, and VRAM allocations.
type ModelLoader struct {
	Base     *BaseModelRunner
	Reader   *gguf.Reader
	Provider TensorFloat32Provider
	Resolver *resolver.Resolver
	// LazyUpload makes GetGPUWeight return a LazyWeight handle instead of a resident
	// device copy (see LazyWeight). Only graph weight packers can consume the handles;
	// use GetEagerGPUWeight for tensors kernels read directly.
	LazyUpload bool
	// Policy are the named parameters of the weight-format rule (weightFormat.go); the zero value means DefaultFormatPolicy.
	Policy     FormatPolicy
	formatted  map[string]FormattedWeight
	gpuWeights map[string]backend.DevicePtr
	cpuTensors map[string][]float32
	lazy       map[string]*LazyWeight
	mu         sync.RWMutex
}

// WeightManager is an alias for ModelLoader for compatibility across model families.
type WeightManager = ModelLoader

// NewModelLoader builds a loader over a GGUF reader. A nil reader yields a loader
// with a truly nil Provider (not a non-nil interface wrapping a nil pointer).
func NewModelLoader(base *BaseModelRunner, reader *gguf.Reader, res *resolver.Resolver) *ModelLoader {
	if reader == nil {
		return NewModelLoaderWithProvider(base, nil, res)
	}
	return NewModelLoaderWithProvider(base, reader, res)
}

// TODO: add comment
func NewModelLoaderWithProvider(base *BaseModelRunner, provider TensorFloat32Provider, res *resolver.Resolver) *ModelLoader {
	if res == nil && provider != nil {
		res = resolver.NewResolver(provider)
	}
	var gReader *gguf.Reader
	if r, ok := provider.(*gguf.Reader); ok {
		gReader = r
	}
	return &ModelLoader{
		Base:       base,
		Reader:     gReader,
		Provider:   provider,
		Resolver:   res,
		gpuWeights: make(map[string]backend.DevicePtr),
		cpuTensors: make(map[string][]float32),
		lazy:       make(map[string]*LazyWeight),
	}
}

// TODO: add comment
func NewWeightManager(base *BaseModelRunner, reader *gguf.Reader, res *resolver.Resolver) *WeightManager {
	return NewModelLoader(base, reader, res)
}

// TODO: add comment
func NewWeightManagerWithProvider(base *BaseModelRunner, provider TensorFloat32Provider, res *resolver.Resolver) *WeightManager {
	return NewModelLoaderWithProvider(base, provider, res)
}

func (wm *ModelLoader) getDriver() backend.GPUDriver {
	if wm != nil && wm.Base != nil && wm.Base.Gpuer != nil {
		return wm.Base.Gpuer.Driver
	}
	return nil
}

func (wm *ModelLoader) getProvider() TensorFloat32Provider {
	if wm.Provider != nil {
		return wm.Provider
	}
	if wm.Reader != nil {
		return wm.Reader
	}
	return nil
}

// TODO: add comment
func (wm *ModelLoader) GetTensor(name string) ([]float32, error) {
	if wm == nil {
		return nil, fmt.Errorf("ModelLoader is nil")
	}

	wm.mu.RLock()
	if t, ok := wm.cpuTensors[name]; ok {
		wm.mu.RUnlock()
		return t, nil
	}
	wm.mu.RUnlock()

	prov := wm.getProvider()
	if prov == nil {
		return nil, fmt.Errorf("tensor provider is nil")
	}

	if wm.Resolver == nil {
		wm.Resolver = resolver.NewResolver(prov)
	}

	resolved := wm.Resolver.ResolveKey(name)
	if t, err := prov.GetTensorFloat32(resolved); err == nil && len(t) > 0 {
		wm.mu.Lock()
		wm.cpuTensors[name] = t
		wm.mu.Unlock()
		return t, nil
	}

	var candidates []string
	candidates = append(candidates, name)

	if strings.HasPrefix(name, "model.diffusion_model.") || strings.HasPrefix(name, "diffusion_model.") {
		clean := strings.TrimPrefix(name, "model.diffusion_model.")
		clean = strings.TrimPrefix(clean, "diffusion_model.")
		switch clean {
		case "conv_in.weight":
			candidates = append(candidates, "model.diffusion_model.input_blocks.0.0.weight", "input_blocks.0.0.weight")
		case "conv_in.bias":
			candidates = append(candidates, "model.diffusion_model.input_blocks.0.0.bias", "input_blocks.0.0.bias")
		case "conv_out.weight":
			candidates = append(candidates, "model.diffusion_model.out.2.weight", "out.2.weight")
		case "conv_out.bias":
			candidates = append(candidates, "model.diffusion_model.out.2.bias", "out.2.bias")
		}
		candidates = append(candidates, "model.diffusion_model."+clean, "diffusion_model."+clean)
	} else if strings.HasPrefix(name, "first_stage_model.") || strings.HasPrefix(name, "decoder.") {
		clean := strings.TrimPrefix(name, "first_stage_model.decoder.")
		clean = strings.TrimPrefix(clean, "first_stage_model.encoder.")
		clean = strings.TrimPrefix(clean, "first_stage_model.")
		clean = strings.TrimPrefix(clean, "decoder.")

		var subAlts []string
		subAlts = append(subAlts, clean)
		if strings.Contains(clean, "in_layers.0") {
			subAlts = append(subAlts, strings.ReplaceAll(clean, "in_layers.0", "norm1"))
		}
		if strings.Contains(clean, "in_layers.2") {
			subAlts = append(subAlts, strings.ReplaceAll(clean, "in_layers.2", "conv1"))
		}
		if strings.Contains(clean, "out_layers.0") {
			subAlts = append(subAlts, strings.ReplaceAll(clean, "out_layers.0", "norm2"))
		}
		if strings.Contains(clean, "out_layers.3") {
			subAlts = append(subAlts, strings.ReplaceAll(clean, "out_layers.3", "conv2"))
		}
		if strings.Contains(clean, "skip_connection") {
			subAlts = append(subAlts, strings.ReplaceAll(clean, "skip_connection", "nin_shortcut"))
		}

		for _, s := range subAlts {
			candidates = append(candidates,
				"first_stage_model.decoder."+s,
				"first_stage_model.encoder."+s,
				"first_stage_model."+s,
				"decoder."+s,
			)
			if strings.Contains(s, "block.") {
				alt := strings.ReplaceAll(s, "block.", "block_")
				candidates = append(candidates,
					"first_stage_model.decoder."+alt,
					"first_stage_model.encoder."+alt,
					"first_stage_model."+alt,
					"decoder."+alt,
				)
			} else if strings.Contains(s, "block_") {
				alt := strings.ReplaceAll(s, "block_", "block.")
				candidates = append(candidates,
					"first_stage_model.decoder."+alt,
					"first_stage_model.encoder."+alt,
					"first_stage_model."+alt,
					"decoder."+alt,
				)
			}
		}
	} else {
		clean := name
		switch clean {
		case "conv_in.weight":
			candidates = append(candidates, "model.diffusion_model.input_blocks.0.0.weight", "input_blocks.0.0.weight")
		case "conv_in.bias":
			candidates = append(candidates, "model.diffusion_model.input_blocks.0.0.bias", "input_blocks.0.0.bias")
		case "conv_out.weight":
			candidates = append(candidates, "model.diffusion_model.out.2.weight", "out.2.weight")
		case "conv_out.bias":
			candidates = append(candidates, "model.diffusion_model.out.2.bias", "out.2.bias")
		}
		candidates = append(candidates,
			"model.diffusion_model."+clean,
			"diffusion_model."+clean,
			"cond_stage_model.transformer.text_model."+clean,
			"cond_stage_model.transformer."+clean,
			"text_model."+clean,
			clean,
			"first_stage_model.decoder."+clean,
			"first_stage_model."+clean,
		)
	}

	for _, cand := range candidates {
		t, err := prov.GetTensorFloat32(cand)
		if err == nil && len(t) > 0 {
			wm.mu.Lock()
			wm.cpuTensors[name] = t
			wm.mu.Unlock()
			return t, nil
		}
	}

	return nil, fmt.Errorf("tensor %q not found in model provider", name)
}

// TODO: add comment
func (wm *ModelLoader) HasWeight(name string) bool {
	if wm == nil {
		return false
	}
	if wm.LazyUpload {
		if _, ok := wm.providerName(name); ok {
			return true
		}
	}
	t, err := wm.GetTensor(name)
	return err == nil && len(t) > 0
}

// TODO: add comment
func (wm *ModelLoader) GetGPUWeight(name string) backend.DevicePtr {
	if wm == nil {
		return nil
	}
	if wm.LazyUpload {
		if l := wm.lazyWeight(name); l != nil {
			return l
		}
	}
	return wm.GetEagerGPUWeight(name)
}

// GetEagerGPUWeight uploads the tensor into its own resident device buffer (cached),
// whatever LazyUpload says. Use it for tensors a kernel reads directly, such as an
// embedding table.
func (wm *ModelLoader) GetEagerGPUWeight(name string) backend.DevicePtr {
	if wm == nil {
		return nil
	}

	wm.mu.RLock()
	if ptr, ok := wm.gpuWeights[name]; ok && ptr != nil {
		wm.mu.RUnlock()
		return ptr
	}
	wm.mu.RUnlock()

	t, err := wm.GetTensor(name)
	if err != nil || len(t) == 0 {
		return nil
	}

	driver := wm.getDriver()
	if driver == nil {
		return nil
	}

	bytes := Float32ToBytes(t)
	dPtr, err := driver.Alloc(int64(len(bytes)))
	if err != nil {
		panic(fmt.Sprintf("CRITICAL: VRAM allocation failed for weight tensor %q (%d bytes): %v", name, len(bytes), err))
	}

	if err := driver.MemcpyH2D(dPtr, bytes); err != nil {
		_ = driver.Free(dPtr)
		panic(fmt.Sprintf("CRITICAL: MemcpyH2D failed for weight tensor %q: %v", name, err))
	}

	wm.mu.Lock()
	wm.gpuWeights[name] = dPtr
	wm.mu.Unlock()

	return dPtr
}

// TODO: add comment
func (wm *ModelLoader) GetOptionalGPUWeight(name string) backend.DevicePtr {
	if wm == nil || !wm.HasWeight(name) {
		return nil
	}
	return wm.GetGPUWeight(name)
}

// TODO: add comment
func (wm *ModelLoader) ResolveConv2D(prefix string) (backend.DevicePtr, backend.DevicePtr) {
	wKey := prefix + ".weight"
	bKey := prefix + ".bias"
	return wm.GetGPUWeight(wKey), wm.GetOptionalGPUWeight(bKey)
}

// TODO: add comment
func (wm *ModelLoader) ResolveOptionalConv2D(prefix string) (backend.DevicePtr, backend.DevicePtr) {
	wKey := prefix + ".weight"
	bKey := prefix + ".bias"
	return wm.GetOptionalGPUWeight(wKey), wm.GetOptionalGPUWeight(bKey)
}

// TODO: add comment
func (wm *ModelLoader) ResolveNorm(prefix string) (backend.DevicePtr, backend.DevicePtr) {
	return wm.ResolveConv2D(prefix)
}

// TODO: add comment
func (wm *ModelLoader) ResolveOptionalNorm(prefix string) (backend.DevicePtr, backend.DevicePtr) {
	return wm.ResolveOptionalConv2D(prefix)
}

// TODO: add comment
func (wm *ModelLoader) ResolveLinear(prefix string) (backend.DevicePtr, backend.DevicePtr) {
	return wm.ResolveConv2D(prefix)
}

// TODO: add comment
func (wm *ModelLoader) ResolveOptionalLinear(prefix string) (backend.DevicePtr, backend.DevicePtr) {
	return wm.ResolveOptionalConv2D(prefix)
}

// TODO: add comment
func (wm *ModelLoader) ResolveSelfAttention(prefix string) model.SelfAttentionWeights {
	if wm == nil {
		return model.SelfAttentionWeights{}
	}
	var w model.SelfAttentionWeights
	w.QueryWeight, w.QueryBias = wm.ResolveOptionalLinear(prefix + ".to_q")
	w.KeyWeight, w.KeyBias = wm.ResolveOptionalLinear(prefix + ".to_k")
	w.ValueWeight, w.ValueBias = wm.ResolveOptionalLinear(prefix + ".to_v")
	w.OutWeight, w.OutBias = wm.ResolveOptionalLinear(prefix + ".to_out.0")
	if w.OutWeight == nil {
		w.OutWeight, w.OutBias = wm.ResolveOptionalLinear(prefix + ".to_out")
	}
	return w
}

// TODO: add comment
func (wm *ModelLoader) ResolveCrossAttention(prefix string) model.CrossAttentionWeights {
	if wm == nil {
		return model.CrossAttentionWeights{}
	}
	var w model.CrossAttentionWeights
	w.QueryWeight, w.QueryBias = wm.ResolveOptionalLinear(prefix + ".to_q")
	w.KeyWeight, w.KeyBias = wm.ResolveOptionalLinear(prefix + ".to_k")
	w.ValueWeight, w.ValueBias = wm.ResolveOptionalLinear(prefix + ".to_v")
	w.OutWeight, w.OutBias = wm.ResolveOptionalLinear(prefix + ".to_out.0")
	if w.OutWeight == nil {
		w.OutWeight, w.OutBias = wm.ResolveOptionalLinear(prefix + ".to_out")
	}
	return w
}

// TODO: add comment
func (wm *ModelLoader) ResolveResNet2D(prefix string) model.ResNet2DWeights {
	if wm == nil {
		return model.ResNet2DWeights{}
	}
	var w model.ResNet2DWeights
	w.InNormWeight, w.InNormBias = wm.ResolveConv2D(prefix + ".in_layers.0")
	w.InConvWeight, w.InConvBias = wm.ResolveConv2D(prefix + ".in_layers.2")
	w.EmbProjWeight, w.EmbProjBias = wm.ResolveOptionalConv2D(prefix + ".emb_layers.1")
	w.OutNormWeight, w.OutNormBias = wm.ResolveConv2D(prefix + ".out_layers.0")
	w.OutConvWeight, w.OutConvBias = wm.ResolveConv2D(prefix + ".out_layers.3")
	w.SkipConvWeight, w.SkipConvBias = wm.ResolveOptionalConv2D(prefix + ".skip_connection")
	if w.SkipConvWeight == nil {
		w.SkipConvWeight, w.SkipConvBias = wm.ResolveOptionalConv2D(prefix + ".nin_shortcut")
	}
	if w.SkipConvWeight == nil {
		w.SkipConvWeight, w.SkipConvBias = wm.ResolveOptionalConv2D(prefix + ".conv_shortcut")
	}
	return w
}

// TODO: add comment
func (wm *ModelLoader) ResolveSpatialTransformer(prefix string) model.SpatialTransformerWeights {
	if wm == nil {
		return model.SpatialTransformerWeights{}
	}
	var w model.SpatialTransformerWeights
	w.NormWeight, w.NormBias = wm.ResolveOptionalNorm(prefix + ".norm")
	w.ProjInWeight, w.ProjInBias = wm.ResolveOptionalConv2D(prefix + ".proj_in")
	tbl := prefix + ".transformer_blocks.0"
	w.Norm1Weight, w.Norm1Bias = wm.ResolveOptionalNorm(tbl + ".norm1")
	w.Attn1 = wm.ResolveSelfAttention(tbl + ".attn1")
	w.Norm2Weight, w.Norm2Bias = wm.ResolveOptionalNorm(tbl + ".norm2")
	w.Attn2 = wm.ResolveCrossAttention(tbl + ".attn2")
	w.Norm3Weight, w.Norm3Bias = wm.ResolveOptionalNorm(tbl + ".norm3")
	w.FFProjWeight, w.FFProjBias = wm.ResolveOptionalConv2D(tbl + ".ff.net.0.proj")
	w.FFOutWeight, w.FFOutBias = wm.ResolveOptionalConv2D(tbl + ".ff.net.2")
	w.ProjOutWeight, w.ProjOutBias = wm.ResolveOptionalConv2D(prefix + ".proj_out")
	if w.ProjInBias != nil {
		w.InnerDim = int(w.ProjInBias.Size() / 4)
	}
	for k := 1; wm.HasWeight(fmt.Sprintf("%s.transformer_blocks.%d.attn1.to_q.weight", prefix, k)); k++ {
		w.ExtraBlocks = append(w.ExtraBlocks, wm.resolveTransformerBlock(fmt.Sprintf("%s.transformer_blocks.%d", prefix, k)))
	}
	return w
}

// resolveTransformerBlock resolves one basic transformer block (self-attention,
// cross-attention, GEGLU feed-forward) under prefix.
func (wm *ModelLoader) resolveTransformerBlock(tbl string) model.TransformerBlockWeights {
	var b model.TransformerBlockWeights
	b.Norm1Weight, b.Norm1Bias = wm.ResolveOptionalNorm(tbl + ".norm1")
	b.Attn1 = model.CrossAttentionWeights(wm.ResolveSelfAttention(tbl + ".attn1"))
	b.Norm2Weight, b.Norm2Bias = wm.ResolveOptionalNorm(tbl + ".norm2")
	b.Attn2 = wm.ResolveCrossAttention(tbl + ".attn2")
	b.Norm3Weight, b.Norm3Bias = wm.ResolveOptionalNorm(tbl + ".norm3")
	b.FFN.GateWeight, b.FFN.GateBias = wm.ResolveOptionalConv2D(tbl + ".ff.net.0.proj")
	b.FFN.DownWeight, b.FFN.DownBias = wm.ResolveOptionalConv2D(tbl + ".ff.net.2")
	return b
}

// TODO: add comment
func (wm *ModelLoader) Close() {
	if wm == nil {
		return
	}
	wm.mu.Lock()
	defer wm.mu.Unlock()

	driver := wm.getDriver()
	if driver != nil {
		for _, ptr := range wm.gpuWeights {
			if ptr != nil {
				_ = driver.Free(ptr)
			}
		}
		for _, w := range wm.formatted {
			FreeWeight(driver, w)
		}
	}
	wm.formatted = nil
	wm.gpuWeights = make(map[string]backend.DevicePtr)
	wm.cpuTensors = make(map[string][]float32)
	wm.lazy = make(map[string]*LazyWeight)
}

// TODO: add comment
func (wm *ModelLoader) Free() {
	wm.Close()
}
