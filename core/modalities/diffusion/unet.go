package diffusion

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/model"
)

// TODO: add comment
func attnHeadDim(innerDim, channels, numHeads int) int {
	if numHeads <= 0 {
		numHeads = 1
	}
	if innerDim > 0 && innerDim%numHeads == 0 {
		return innerDim / numHeads
	}
	return channels / numHeads
}

var defaultInputBlocks = []unetInputBlockConfig{
	{Index: 1, InChannels: 320, OutChannels: 320, IsDownsample: false, HasTransformer: true},
	{Index: 2, InChannels: 320, OutChannels: 320, IsDownsample: false, HasTransformer: true},
	{Index: 3, InChannels: 320, OutChannels: 320, IsDownsample: true, HasTransformer: false},
	{Index: 4, InChannels: 320, OutChannels: 640, IsDownsample: false, HasTransformer: true},
	{Index: 5, InChannels: 640, OutChannels: 640, IsDownsample: false, HasTransformer: true},
	{Index: 6, InChannels: 640, OutChannels: 640, IsDownsample: true, HasTransformer: false},
	{Index: 7, InChannels: 640, OutChannels: 1280, IsDownsample: false, HasTransformer: true},
	{Index: 8, InChannels: 1280, OutChannels: 1280, IsDownsample: false, HasTransformer: true},
	{Index: 9, InChannels: 1280, OutChannels: 1280, IsDownsample: true, HasTransformer: false},
	{Index: 10, InChannels: 1280, OutChannels: 1280, IsDownsample: false, HasTransformer: false},
	{Index: 11, InChannels: 1280, OutChannels: 1280, IsDownsample: false, HasTransformer: false},
}

var defaultOutputBlocks = []unetOutputBlockConfig{
	{Index: 0, InChannels: 1280, SkipChannels: 1280, OutChannels: 1280, SkipIndex: 11, IsUpsample: false, HasTransformer: false},
	{Index: 1, InChannels: 1280, SkipChannels: 1280, OutChannels: 1280, SkipIndex: 10, IsUpsample: false, HasTransformer: false},
	{Index: 2, InChannels: 1280, SkipChannels: 1280, OutChannels: 1280, SkipIndex: 9, IsUpsample: true, HasTransformer: false},
	{Index: 3, InChannels: 1280, SkipChannels: 1280, OutChannels: 1280, SkipIndex: 8, IsUpsample: false, HasTransformer: true},
	{Index: 4, InChannels: 1280, SkipChannels: 1280, OutChannels: 1280, SkipIndex: 7, IsUpsample: false, HasTransformer: true},
	{Index: 5, InChannels: 1280, SkipChannels: 640, OutChannels: 1280, SkipIndex: 6, IsUpsample: true, HasTransformer: true},
	{Index: 6, InChannels: 1280, SkipChannels: 640, OutChannels: 640, SkipIndex: 5, IsUpsample: false, HasTransformer: true},
	{Index: 7, InChannels: 640, SkipChannels: 640, OutChannels: 640, SkipIndex: 4, IsUpsample: false, HasTransformer: true},
	{Index: 8, InChannels: 640, SkipChannels: 320, OutChannels: 640, SkipIndex: 3, IsUpsample: true, HasTransformer: true},
	{Index: 9, InChannels: 640, SkipChannels: 320, OutChannels: 320, SkipIndex: 2, IsUpsample: false, HasTransformer: true},
	{Index: 10, InChannels: 320, SkipChannels: 320, OutChannels: 320, SkipIndex: 1, IsUpsample: false, HasTransformer: true},
	{Index: 11, InChannels: 320, SkipChannels: 320, OutChannels: 320, SkipIndex: 0, IsUpsample: false, HasTransformer: true},
}

func init() {
	for i := range defaultOutputBlocks {
		defaultOutputBlocks[i].HasResBlock = true
		defaultOutputBlocks[i].TransformerPrefix = fmt.Sprintf("output_blocks.%d.1", defaultOutputBlocks[i].Index)
		if defaultOutputBlocks[i].IsUpsample {
			if defaultOutputBlocks[i].HasTransformer {
				defaultOutputBlocks[i].UpsampleSubIndex = 2
			} else {
				defaultOutputBlocks[i].UpsampleSubIndex = 1
			}
		}
	}
}

// TODO: add comment
func wmChannelsOf(wm *core.WeightManager, name string) int {
	if wm == nil {
		return 0
	}
	t, err := wm.GetTensor(name)
	if err != nil {
		return 0
	}
	return len(t)
}

// TODO: add comment
func discoverInputBlocks(wm *core.WeightManager) []unetInputBlockConfig {
	if wm == nil {
		return defaultInputBlocks
	}
	var blocks []unetInputBlockConfig
	currChannels := wmChannelsOf(wm, "input_blocks.0.0.bias")
	if currChannels == 0 {
		return defaultInputBlocks
	}
	const maxIdx = 30
	for idx := 1; idx <= maxIdx; idx++ {
		prefix := fmt.Sprintf("input_blocks.%d", idx)
		hasResBlock := wm.HasWeight(prefix + ".0.in_layers.0.weight")
		hasDownsampleOp := wm.HasWeight(prefix + ".0.op.weight")
		switch {
		case hasDownsampleOp && !hasResBlock:
			outC := wmChannelsOf(wm, prefix+".0.op.bias")
			if outC == 0 {
				outC = currChannels
			}
			blocks = append(blocks, unetInputBlockConfig{Index: idx, InChannels: currChannels, OutChannels: outC, IsDownsample: true})
			currChannels = outC
		case hasResBlock:
			inC := wmChannelsOf(wm, prefix+".0.in_layers.0.weight")
			outC := wmChannelsOf(wm, prefix+".0.out_layers.0.weight")
			if outC == 0 {
				outC = inC
			}
			blocks = append(blocks, unetInputBlockConfig{
				Index:          idx,
				InChannels:     inC,
				OutChannels:    outC,
				HasTransformer: wm.HasWeight(prefix + ".1.proj_in.weight"),
			})
			currChannels = outC
		default:
		}
	}
	if len(blocks) == 0 {
		return defaultInputBlocks
	}
	return blocks
}

// TODO: add comment
func discoverOutputBlocks(wm *core.WeightManager, inputBlocks []unetInputBlockConfig, hasMiddleBlock bool) []unetOutputBlockConfig {
	if wm == nil {
		return defaultOutputBlocks
	}
	convInChannels := wmChannelsOf(wm, "input_blocks.0.0.bias")
	if convInChannels == 0 {
		return defaultOutputBlocks
	}
	pushed := make([]int, 0, len(inputBlocks)+1)
	pushed = append(pushed, convInChannels)
	for _, blk := range inputBlocks {
		pushed = append(pushed, blk.OutChannels)
	}

	currChannels := pushed[len(pushed)-1]

	var blocks []unetOutputBlockConfig
	upStageIdx, upStageChannels, upStageLocalIdx := -1, -1, 0
	const maxIdx = 30
	for idx := 0; idx <= maxIdx; idx++ {
		prefix := fmt.Sprintf("output_blocks.%d", idx)
		hasResBlock := wm.HasWeight(prefix + ".0.in_layers.0.weight")
		upsampleSubIndex := 0
		isUpsample := false
		for _, si := range [3]int{0, 1, 2} {
			if wm.HasWeight(fmt.Sprintf("%s.%d.conv.weight", prefix, si)) {
				upsampleSubIndex = si
				isUpsample = true
				break
			}
		}
		hasTransformer := wm.HasWeight(prefix + ".1.proj_in.weight")
		if !hasResBlock && !isUpsample && !hasTransformer {
			continue
		}

		cfg := unetOutputBlockConfig{Index: idx, IsUpsample: isUpsample, HasTransformer: hasTransformer, HasResBlock: hasResBlock, UpsampleSubIndex: upsampleSubIndex, TransformerPrefix: prefix + ".1"}
		if hasResBlock {
			if len(pushed) == 0 {
				break
			}
			skipC := pushed[len(pushed)-1]
			pushed = pushed[:len(pushed)-1]
			outC := wmChannelsOf(wm, prefix+".0.out_layers.0.weight")
			if outC == 0 {
				outC = currChannels
			}
			cfg.InChannels = currChannels
			cfg.SkipChannels = skipC
			cfg.OutChannels = outC
			currChannels = outC

			if outC != upStageChannels {
				upStageIdx++
				upStageChannels = outC
				upStageLocalIdx = 0
			}
			if !cfg.HasTransformer {
				aliasPrefix := fmt.Sprintf("up_blocks.%d.attentions.%d", upStageIdx, upStageLocalIdx)
				if wm.HasWeight(aliasPrefix + ".proj_in.weight") {
					cfg.HasTransformer = true
					cfg.TransformerPrefix = aliasPrefix
				}
			}
			upStageLocalIdx++
		} else {
			cfg.InChannels = currChannels
			cfg.OutChannels = currChannels
		}
		blocks = append(blocks, cfg)
	}
	if len(blocks) == 0 {
		return defaultOutputBlocks
	}
	return blocks
}

// UNetConfig holds the architecture parameters that differ between U-Net families.
// The zero value is SD 1.5.
type UNetConfig struct {
	// HeadDim, when > 0, fixes the attention head width and derives the head count
	// from the block width (SDXL: 64). Otherwise the head count is Spec.UNet.NumHeads
	// (SD 1.5: 8) and the width follows from it.
	HeadDim int
	// ContextDim is the width of the cross-attention context: 768 for SD 1.5 (the
	// default when 0), 2048 for SDXL.
	ContextDim int
	// AddEmbedIn > 0 enables the SDXL add_embedding MLP with this input width (2816).
	AddEmbedIn int
}

// UNetDenoisingRunner executes UNet noise prediction (SD 1.5 / SDXL) on GPU VRAM.
type UNetDenoisingRunner struct {
	// Config selects the U-Net family; the zero value is SD 1.5.
	Config UNetConfig

	// graphCache holds the compiled ICB program per latent resolution; see
	// PredictNoiseDevICB. Empty until the compiled path is first used.
	graphCache unetGraphCache
	// tembGraph holds the compiled standalone timestep-embedding region.
	tembMu sync.Mutex
	// ts computes the sinusoidal timestep embedding on the device (compiled, cached per shape).
	ts        timestepEmbedder
	tembGraph *compiledTembGraph
	// cfgCache holds the compiled guidance region; see cfgGraph.go.
	cfgCache cfgGraphCache

	// control is the ControlNet run alongside the U-Net, with its conditioning
	// scale and the staged control image (see SetControl); nil when off.
	controlMu    sync.Mutex
	control      *ControlNetRunner
	controlScale float32
	controlHint  backend.DevicePtr
	controlH     int
	controlW     int

	Base       *core.BaseModelRunner
	GGUFReader *gguf.Reader
	Resolver   *resolver.Resolver
	Spec       *model.ModelSpec
	Weights    *core.WeightManager
	BufferPool *gkvcache.BufferPool
	Driver     backend.GPUDriver
	Engine     backend.MathEngine
	Stream     backend.Stream
	resolved   *unetPreResolvedWeights
}

// SetControl turns the ControlNet on for the following noise predictions: the
// compiled U-Net program then also runs c on the control image dHint (3 x h x w
// floats, CHW in [0,1], h and w 8x the latent size) and adds its residuals,
// scaled by scale, to the skip connections and the middle block. The image
// buffer stays owned by the caller and must outlive the predictions. A nil c or
// a scale of 0 turns the ControlNet off.
func (u *UNetDenoisingRunner) SetControl(c *ControlNetRunner, scale float32, dHint backend.DevicePtr, h, w int) {
	u.controlMu.Lock()
	defer u.controlMu.Unlock()
	if c == nil || scale == 0 || dHint == nil {
		c, scale, dHint, h, w = nil, 0, nil, 0, 0
	}
	u.control, u.controlScale, u.controlHint, u.controlH, u.controlW = c, scale, dHint, h, w
	if u.Driver != nil {
		u.graphCache.releaseStaleControl(u.Driver, c, scale)
	}
}

// controlState returns the active ControlNet configuration.
func (u *UNetDenoisingRunner) controlState() (*ControlNetRunner, float32, backend.DevicePtr, int, int) {
	u.controlMu.Lock()
	defer u.controlMu.Unlock()
	return u.control, u.controlScale, u.controlHint, u.controlH, u.controlW
}

// ReleaseCompiled drops the compiled programs, which hold packed copies of the
// weights; they are rebuilt on the next prediction. Call it after the resident
// weights were modified in place (see LoRAManager.Apply).
func (u *UNetDenoisingRunner) ReleaseCompiled() {
	if u.Driver == nil {
		return
	}
	u.graphCache.release(u.Driver)
	u.tembMu.Lock()
	if u.tembGraph != nil {
		u.tembGraph.g.ReleasePools(u.Driver)
		u.tembGraph = nil
	}
	u.ts.release()
	u.tembMu.Unlock()
}

// TODO: add comment
func NewUNetDenoisingRunnerWithProvider(base *core.BaseModelRunner, provider core.TensorFloat32Provider) *UNetDenoisingRunner {
	var res *resolver.Resolver
	if provider != nil {
		res = resolver.NewResolver(provider)
	}
	u := &UNetDenoisingRunner{
		Base:     base,
		Resolver: res,
		Spec:     model.PresetSD15(),
		Weights:  core.NewWeightManagerWithProvider(base, provider, res),
	}
	if r, ok := provider.(*gguf.Reader); ok {
		u.GGUFReader = r
	}
	if base != nil && base.Gpuer != nil {
		u.Driver = base.Gpuer.Driver
		u.Engine = base.Gpuer.Engine
		if u.Driver != nil {
			u.BufferPool = gkvcache.NewBufferPool(u.Driver)
			u.Stream, _ = u.Driver.CreateStream()
		}
	}
	return u
}

// TODO: add comment
func NewUNetDenoisingRunner(base *core.BaseModelRunner, reader *gguf.Reader) *UNetDenoisingRunner {
	return NewUNetDenoisingRunnerWithProvider(base, reader)
}

func (u *UNetDenoisingRunner) initPreResolved() *unetPreResolvedWeights {
	if u.resolved != nil {
		return u.resolved
	}
	r := &unetPreResolvedWeights{}
	r.ConvInW, r.ConvInB = u.Weights.ResolveConv2D("input_blocks.0.0")
	r.TimeEmbed0W, r.TimeEmbed0B = u.Weights.ResolveConv2D("time_embed.0")
	r.TimeEmbed2W, r.TimeEmbed2B = u.Weights.ResolveConv2D("time_embed.2")

	r.InputBlocks = discoverInputBlocks(u.Weights)
	hasMiddleBlock := u.Weights.HasWeight("middle_block.0.in_layers.0.weight")
	r.OutputBlocks = discoverOutputBlocks(u.Weights, r.InputBlocks, hasMiddleBlock)

	r.InputDownsampleW = make([]backend.DevicePtr, len(r.InputBlocks))
	r.InputDownsampleB = make([]backend.DevicePtr, len(r.InputBlocks))
	r.InputResBlocks = make([]ResNet2DBlock, len(r.InputBlocks))
	r.InputSTBlocks = make([]SpatialTransformerBlock, len(r.InputBlocks))

	for i, blk := range r.InputBlocks {
		prefix := fmt.Sprintf("input_blocks.%d", blk.Index)
		if blk.IsDownsample {
			r.InputDownsampleW[i], r.InputDownsampleB[i] = u.Weights.ResolveConv2D(prefix + ".0.op")
		} else {
			r.InputResBlocks[i] = ResNet2DBlock{
				Prefix:      prefix + ".0",
				InChannels:  blk.InChannels,
				OutChannels: blk.OutChannels,
				EmbDim:      1280,
				Weights:     u.Weights.ResolveResNet2D(prefix + ".0"),
			}
			if blk.HasTransformer {
				stWeights := u.Weights.ResolveSpatialTransformer(prefix + ".1")
				numHeads, headDim := u.headsFor(stWeights.InnerDim, blk.OutChannels)
				r.InputSTBlocks[i] = SpatialTransformerBlock{
					Prefix:     prefix + ".1",
					Channels:   blk.OutChannels,
					NumHeads:   numHeads,
					HeadDim:    headDim,
					ContextDim: u.contextDim(),
					Weights:    stWeights,
				}
			}
		}
	}

	r.MidResBlock0 = ResNet2DBlock{
		Prefix:      "middle_block.0",
		InChannels:  1280,
		OutChannels: 1280,
		EmbDim:      1280,
		Weights:     u.Weights.ResolveResNet2D("middle_block.0"),
	}
	midSTWeights := u.Weights.ResolveSpatialTransformer("middle_block.1")
	midHeads, midHeadDim := u.headsFor(midSTWeights.InnerDim, 1280)
	r.MidSTBlock1 = SpatialTransformerBlock{
		Prefix:     "middle_block.1",
		Channels:   1280,
		NumHeads:   midHeads,
		HeadDim:    midHeadDim,
		ContextDim: u.contextDim(),
		Weights:    midSTWeights,
	}
	r.MidResBlock2 = ResNet2DBlock{
		Prefix:      "middle_block.2",
		InChannels:  1280,
		OutChannels: 1280,
		EmbDim:      1280,
		Weights:     u.Weights.ResolveResNet2D("middle_block.2"),
	}

	r.OutputResBlocks = make([]ResNet2DBlock, len(r.OutputBlocks))
	r.OutputSTBlocks = make([]SpatialTransformerBlock, len(r.OutputBlocks))
	r.OutputUpsampleW = make([]backend.DevicePtr, len(r.OutputBlocks))
	r.OutputUpsampleB = make([]backend.DevicePtr, len(r.OutputBlocks))

	for i, blk := range r.OutputBlocks {
		prefix := fmt.Sprintf("output_blocks.%d", blk.Index)
		if blk.HasResBlock {
			resInC := blk.InChannels + blk.SkipChannels
			r.OutputResBlocks[i] = ResNet2DBlock{
				Prefix:      prefix + ".0",
				InChannels:  resInC,
				OutChannels: blk.OutChannels,
				EmbDim:      1280,
				Weights:     u.Weights.ResolveResNet2D(prefix + ".0"),
			}
		}
		if blk.HasTransformer {
			stWeights := u.Weights.ResolveSpatialTransformer(blk.TransformerPrefix)
			numHeads, headDim := u.headsFor(stWeights.InnerDim, blk.OutChannels)
			r.OutputSTBlocks[i] = SpatialTransformerBlock{
				Prefix:     blk.TransformerPrefix,
				Channels:   blk.OutChannels,
				NumHeads:   numHeads,
				HeadDim:    headDim,
				ContextDim: u.contextDim(),
				Weights:    stWeights,
			}
		}
		if blk.IsUpsample {
			convPrefix := fmt.Sprintf("%s.%d.conv", prefix, blk.UpsampleSubIndex)
			r.OutputUpsampleW[i], r.OutputUpsampleB[i] = u.Weights.ResolveConv2D(convPrefix)
		}
	}

	if u.Config.AddEmbedIn > 0 {
		r.AddEmbedIn = u.Config.AddEmbedIn
		r.AddEmbed1W, r.AddEmbed1B = u.Weights.ResolveConv2D("add_embedding.linear_1")
		r.AddEmbed2W, r.AddEmbed2B = u.Weights.ResolveConv2D("add_embedding.linear_2")
	}

	r.OutNormW, r.OutNormB = u.Weights.ResolveNorm("out.0")
	r.OutConvW, r.OutConvB = u.Weights.ResolveConv2D("out.2")
	if r.OutConvW == nil {
		r.OutConvW, r.OutConvB = u.Weights.ResolveConv2D("conv_out")
	}

	u.resolved = r
	return u.resolved
}

func (u *UNetDenoisingRunner) gpuCtx() core.GPUContext {
	return core.GPUContext{
		Driver:     u.Driver,
		Stream:     u.Stream,
		BufferPool: nil,
		Weights:    u.Weights,
	}
}

func (u *UNetDenoisingRunner) allocBuf(size int64) (backend.DevicePtr, error) {
	return u.gpuCtx().AllocBuf(size)
}

func (u *UNetDenoisingRunner) freeBuf(ptr backend.DevicePtr) {
	u.gpuCtx().FreeBuf(ptr)
}

func (u *UNetDenoisingRunner) AllocBufForTest(size int64) (backend.DevicePtr, error) {
	return u.allocBuf(size)
}

func (u *UNetDenoisingRunner) FreeBufForTest(ptr backend.DevicePtr) {
	u.freeBuf(ptr)
}

func DefaultInputBlocksForTest() []unetInputBlockConfig {
	return defaultInputBlocks
}

func DefaultOutputBlocksForTest() []unetOutputBlockConfig {
	return defaultOutputBlocks
}

// TODO: add comment
func (u *UNetDenoisingRunner) PredictNoise(latents []float32, timestep int, textEmbeddings []float32, latentChannels, h, w int) ([]float32, error) {
	return u.PredictNoiseWithTimeEmb(latents, timestep, textEmbeddings, nil, latentChannels, h, w), nil
}

// TODO: add comment
func (u *UNetDenoisingRunner) PredictNoiseWithTimeEmb(latents []float32, timestep int, textEmbeddings, timeEmb []float32, latentChannels, h, w int) []float32 {
	if u.Driver == nil || u.Engine == nil {
		return make([]float32, latentChannels*h*w)
	}

	numElements := latentChannels * h * w
	dLatents, errL := u.allocBuf(int64(numElements * 4))
	if errL != nil || dLatents == nil {
		return make([]float32, numElements)
	}
	defer u.freeBuf(dLatents)
	_ = u.Driver.MemcpyH2D(dLatents, core.Float32ToBytes(latents))

	var dTextEmb backend.DevicePtr
	if len(textEmbeddings) > 0 {
		dTextEmb, _ = u.allocBuf(int64(len(textEmbeddings) * 4))
		if dTextEmb != nil {
			defer u.freeBuf(dTextEmb)
			_ = u.Driver.MemcpyH2D(dTextEmb, core.Float32ToBytes(textEmbeddings))
		}
	}

	var dTimeEmb backend.DevicePtr
	if len(timeEmb) > 0 {
		dTimeEmb, _ = u.allocBuf(int64(len(timeEmb) * 4))
		if dTimeEmb != nil {
			defer u.freeBuf(dTimeEmb)
			_ = u.Driver.MemcpyH2D(dTimeEmb, core.Float32ToBytes(timeEmb))
		}
	}

	dOutNoise, errDev := u.PredictNoiseDev(dLatents, timestep, dTextEmb, dTimeEmb, latentChannels, h, w)
	if errDev != nil || dOutNoise == nil {
		return make([]float32, numElements)
	}
	defer u.freeBuf(dOutNoise)

	if u.Stream != nil {
		_ = u.Driver.CommitDeferred(u.Stream)
	}

	outBytes := make([]byte, numElements*4)
	if errMem := u.Driver.MemcpyD2H(outBytes, dOutNoise); errMem != nil {
		return make([]float32, numElements)
	}
	return core.BytesToFloat32(outBytes)
}

// TODO: add comment
func (u *UNetDenoisingRunner) PredictNoiseDev(dLatents backend.DevicePtr, timestep int, dTextEmbeddings backend.DevicePtr, dCustomTimeEmb backend.DevicePtr, latentChannels, h, w int) (backend.DevicePtr, error) {
	return u.PredictNoiseDevFloat(dLatents, float64(timestep), dTextEmbeddings, dCustomTimeEmb, latentChannels, h, w)
}

// TODO: add comment
func (u *UNetDenoisingRunner) PredictNoiseDevFloat(dLatents backend.DevicePtr, timestepFloat float64, dTextEmbeddings, dCustomTimeEmb backend.DevicePtr, latentChannels, h, w int) (backend.DevicePtr, error) {
	return u.PredictNoiseDevICB(dLatents, timestepFloat, dTextEmbeddings, dCustomTimeEmb, latentChannels, h, w)
}

func (u *UNetDenoisingRunner) ApplyCFG(dCond, dUncond backend.DevicePtr, numElements int, guidanceScale float32) (backend.DevicePtr, error) {
	return u.applyCFG(dCond, dUncond, numElements, guidanceScale, 0)
}

// TODO: add comment
func (u *UNetDenoisingRunner) ApplyCFGGuidanceRescaled(dCond, dUncond backend.DevicePtr, numElements int, guidanceScale, rescaleFactor float32) (backend.DevicePtr, error) {
	return u.applyCFG(dCond, dUncond, numElements, guidanceScale, rescaleFactor)
}

// TODO: add comment
func (u *UNetDenoisingRunner) applyCFG(dCond, dUncond backend.DevicePtr, numElements int, guidanceScale, rescaleFactor float32) (backend.DevicePtr, error) {
	nnCtx := u.gpuCtx()
	dOut, err := nnCtx.AllocBuf(int64(numElements * 4))
	if err != nil || dOut == nil {
		return nil, fmt.Errorf("ApplyCFG alloc failed: %v", err)
	}
	if errCFG := applyCFGViaGraph(u.Driver, graphModule(u.Engine), nnCtx.DriverContext().Stream,
		&u.cfgCache, dCond, dUncond, dOut, numElements, guidanceScale, rescaleFactor); errCFG != nil {
		nnCtx.FreeBuf(dOut)
		return nil, errCFG
	}
	return dOut, nil
}

// TODO: add comment
func (u *UNetDenoisingRunner) ApplyCFGGuidance(cond, uncond []float32, guidanceScale float32) []float32 {
	out := make([]float32, len(cond))
	for i := range out {
		out[i] = uncond[i] + guidanceScale*(cond[i]-uncond[i])
	}
	return out
}

// TODO: add comment
func (u *UNetDenoisingRunner) ApplyCFGGuidanceDev(dCond, dUncond, dOut backend.DevicePtr, numElements int, guidanceScale float32) error {
	return applyCFGViaGraph(u.Driver, graphModule(u.Engine), u.gpuCtx().DriverContext().Stream,
		&u.cfgCache, dCond, dUncond, dOut, numElements, guidanceScale, 0)
}

// TODO: add comment
func (u *UNetDenoisingRunner) GetResolvedForTest() *unetPreResolvedWeights {
	return u.initPreResolved()
}

// TODO: add comment
func (u *UNetDenoisingRunner) GetGPUContextForTest() core.GPUContext {
	return u.gpuCtx()
}

// TODO: add comment
func (u *UNetDenoisingRunner) ComputeTimeEmbeddingFloatForTest(nnCtx core.GPUContext, timestepFloat float64) backend.DevicePtr {
	return u.computeTimeEmbeddingFloat(nnCtx, timestepFloat)
}

// TODO: add comment
func (u *UNetDenoisingRunner) computeTimeEmbeddingFloat(nnCtx core.GPUContext, timestepFloat float64) backend.DevicePtr {
	if d, err := u.timeEmbeddingViaGraph(nnCtx, timestepFloat); err == nil && d != nil {
		return d
	}
	dTemb, _ := u.ts.embed(nnCtx, []float64{timestepFloat}, 1280)
	return dTemb
}

// TODO: add comment
func (u *UNetDenoisingRunner) GetPreResolvedForTest() *unetPreResolvedWeights {
	return u.initPreResolved()
}

// TODO: add comment
func (u *UNetDenoisingRunner) GPUContextForTest() core.GPUContext {
	return u.gpuCtx()
}

// TODO: add comment
func (u *UNetDenoisingRunner) GetTimeEmbeddingForTest(nnCtx core.GPUContext, timestep int) backend.DevicePtr {
	return u.computeTimeEmbeddingFloat(nnCtx, float64(timestep))
}

// TODO: add comment
func (u *UNetDenoisingRunner) Close() error {
	if u.Driver != nil {
		u.graphCache.release(u.Driver)
		u.cfgCache.release(u.Driver)
		u.tembMu.Lock()
		if u.tembGraph != nil {
			u.tembGraph.g.ReleasePools(u.Driver)
			u.tembGraph = nil
		}
		u.ts.release()
		u.tembMu.Unlock()
	}
	if u.Weights != nil {
		u.Weights.Free()
	}
	return nil
}

// contextDim is the width of the cross-attention context.
func (u *UNetDenoisingRunner) contextDim() int {
	if u.Config.ContextDim > 0 {
		return u.Config.ContextDim
	}
	return 768
}

// headsFor returns the attention head count and head width of a transformer block
// of the given inner width (innerDim, 0 when unknown) at the given channel count.
func (u *UNetDenoisingRunner) headsFor(innerDim, channels int) (numHeads, headDim int) {
	if u.Config.HeadDim > 0 {
		width := innerDim
		if width <= 0 {
			width = channels
		}
		return width / u.Config.HeadDim, u.Config.HeadDim
	}
	numHeads = 8
	if u.Spec != nil && u.Spec.UNet != nil && u.Spec.UNet.NumHeads > 0 {
		numHeads = u.Spec.UNet.NumHeads
	}
	return numHeads, attnHeadDim(innerDim, channels, numHeads)
}
