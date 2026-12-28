package diffusion

import (
	"context"
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/model"
)

// VAEDecoder2D decodes 4-channel latent feature maps into 3-channel RGB image tensors on GPU VRAM.
type VAEDecoder2D struct {
	// graphCache holds the compiled ICB decoder per latent resolution; see
	// DecodeLatentsDevICB. Empty until the compiled path is first used.
	graphCache vaeGraphCache

	Base        *core.BaseModelRunner
	GGUFReader  *gguf.Reader
	Resolver    *resolver.Resolver
	Spec        *model.ModelSpec
	Weights     *core.WeightManager
	BufferPool  *gkvcache.BufferPool
	Driver      backend.GPUDriver
	Engine      backend.MathEngine
	Stream      backend.Stream
	dBias05     backend.DevicePtr
	resolved    *vaePreResolvedWeights
	ScaleFactor float32
	// LatentChannels is the latent width of the VAE: 4 for SD/SDXL (0 selects it), 16 for FLUX.
	LatentChannels int
	// ShiftFactor is the VAE shift_factor added after the 1/ScaleFactor rescale (FLUX: 0.1159);
	// 0 adds nothing.
	ShiftFactor float32
	dShift      backend.DevicePtr
	// FullPrecisionConv runs the decoder convolutions in fp32 instead of the fp16-operand
	// matrix-unit kernel some backends use. The SDXL VAE needs it: its activations reach
	// ~1e5, beyond the fp16 range.
	FullPrecisionConv bool
}

// TODO: add comment
func NewVAEDecoder(base *core.BaseModelRunner) *VAEDecoder2D {
	return NewVAEConvDecoder(base, nil)
}

// TODO: add comment
func NewVAEConvDecoderWithProvider(base *core.BaseModelRunner, provider core.TensorFloat32Provider) *VAEDecoder2D {
	var res *resolver.Resolver
	if provider != nil {
		res = resolver.NewResolver(provider)
	}
	v := &VAEDecoder2D{
		Base:     base,
		Resolver: res,
		Spec:     model.PresetSD15(),
		Weights:  core.NewWeightManagerWithProvider(base, provider, res),
	}
	if r, ok := provider.(*gguf.Reader); ok {
		v.GGUFReader = r
	}
	if base != nil && base.Gpuer != nil {
		v.Driver = base.Gpuer.Driver
		v.Engine = base.Gpuer.Engine
		if v.Driver != nil {
			v.BufferPool = gkvcache.NewBufferPool(v.Driver)
			biasSlice := []float32{0.5, 0.5, 0.5}
			if ptr, err := v.Driver.Alloc(int64(len(biasSlice) * 4)); err == nil && ptr != nil {
				_ = v.Driver.MemcpyH2D(ptr, core.Float32ToBytes(biasSlice))
				v.dBias05 = ptr
			}
		}
	}
	return v
}

// TODO: add comment
func NewVAEConvDecoder(base *core.BaseModelRunner, reader *gguf.Reader) *VAEDecoder2D {
	return NewVAEConvDecoderWithProvider(base, reader)
}

// TODO: add comment
func NewGPUVAEDecoder(base *core.BaseModelRunner, reader *gguf.Reader) *VAEDecoder2D {
	return NewVAEConvDecoder(base, reader)
}

func (v *VAEDecoder2D) gpuCtx() core.GPUContext {
	return core.GPUContext{
		Driver:     v.Driver,
		Stream:     v.Stream,
		BufferPool: nil,
		Weights:    v.Weights,
	}
}

func (v *VAEDecoder2D) allocBuf(size int64) (backend.DevicePtr, error) {
	return v.gpuCtx().AllocBuf(size)
}

func (v *VAEDecoder2D) freeBuf(ptr backend.DevicePtr) {
	v.gpuCtx().FreeBuf(ptr)
}

func (v *VAEDecoder2D) AllocBufForTest(size int64) (backend.DevicePtr, error) {
	return v.allocBuf(size)
}

func (v *VAEDecoder2D) FreeBufForTest(ptr backend.DevicePtr) {
	v.freeBuf(ptr)
}

func (v *VAEDecoder2D) initPreResolved() *vaePreResolvedWeights {
	if v.resolved != nil {
		return v.resolved
	}
	r := &vaePreResolvedWeights{}
	r.PostQuantConvW, r.PostQuantConvB = v.Weights.ResolveConv2D("decoder.post_quant_conv")
	r.ConvInW, r.ConvInB = v.Weights.ResolveConv2D("decoder.conv_in")

	r.MidResBlock1 = ResNet2DBlock{Prefix: "decoder.mid.block.1", InChannels: 512, OutChannels: 512, EmbDim: 0, Weights: v.Weights.ResolveResNet2D("decoder.mid.block.1")}
	r.MidNormW, r.MidNormB = v.Weights.ResolveNorm("decoder.mid.attn_1.norm")
	r.MidQW, r.MidQB = v.Weights.ResolveConv2D("decoder.mid.attn_1.q")
	r.MidKW, r.MidKB = v.Weights.ResolveConv2D("decoder.mid.attn_1.k")
	r.MidVW, r.MidVB = v.Weights.ResolveConv2D("decoder.mid.attn_1.v")
	r.MidOutW, r.MidOutB = v.Weights.ResolveConv2D("decoder.mid.attn_1.proj_out")
	r.MidResBlock2 = ResNet2DBlock{Prefix: "decoder.mid.block.2", InChannels: 512, OutChannels: 512, EmbDim: 0, Weights: v.Weights.ResolveResNet2D("decoder.mid.block.2")}

	stages := []struct {
		prefix string
		inC    int
		outC   int
		hasUp  bool
	}{
		{"decoder.up.3", 512, 512, true},
		{"decoder.up.2", 512, 512, true},
		{"decoder.up.1", 512, 256, true},
		{"decoder.up.0", 256, 128, false},
	}

	r.UpResBlock0 = make([]ResNet2DBlock, len(stages))
	r.UpResBlock1 = make([]ResNet2DBlock, len(stages))
	r.UpResBlock2 = make([]ResNet2DBlock, len(stages))
	r.UpConvW = make([]backend.DevicePtr, len(stages))
	r.UpConvB = make([]backend.DevicePtr, len(stages))

	for i, st := range stages {
		r.UpResBlock0[i] = ResNet2DBlock{Prefix: fmt.Sprintf("%s.block.0", st.prefix), InChannels: st.inC, OutChannels: st.outC, EmbDim: 0, Weights: v.Weights.ResolveResNet2D(fmt.Sprintf("%s.block.0", st.prefix))}
		r.UpResBlock1[i] = ResNet2DBlock{Prefix: fmt.Sprintf("%s.block.1", st.prefix), InChannels: st.outC, OutChannels: st.outC, EmbDim: 0, Weights: v.Weights.ResolveResNet2D(fmt.Sprintf("%s.block.1", st.prefix))}
		r.UpResBlock2[i] = ResNet2DBlock{Prefix: fmt.Sprintf("%s.block.2", st.prefix), InChannels: st.outC, OutChannels: st.outC, EmbDim: 0, Weights: v.Weights.ResolveResNet2D(fmt.Sprintf("%s.block.2", st.prefix))}
		if st.hasUp {
			r.UpConvW[i], r.UpConvB[i] = v.Weights.ResolveConv2D(fmt.Sprintf("%s.upsample.conv", st.prefix))
		}
	}

	r.NormOutW, r.NormOutB = v.Weights.ResolveNorm("decoder.norm_out")
	r.ConvOutW, r.ConvOutB = v.Weights.ResolveConv2D("decoder.conv_out")

	v.resolved = r
	return v.resolved
}

// TODO: add comment
func (v *VAEDecoder2D) DecodeLatentsDev(ctx context.Context, dLatents backend.DevicePtr, latentH, latentW int) (backend.DevicePtr, error) {
	return v.DecodeLatentsDevICB(ctx, dLatents, latentH, latentW)
}

// TODO: add comment
func (v *VAEDecoder2D) Decode(ctx context.Context, latents []float32, latentH, latentW int) ([]float32, error) {
	if v.Driver == nil || v.Engine == nil {
		return nil, fmt.Errorf("VAEDecoder requires GPUDriver and MathEngine")
	}

	latentElements := 4 * latentH * latentW
	dLatents, err := v.allocBuf(int64(latentElements * 4))
	if err != nil || dLatents == nil {
		return nil, fmt.Errorf("Decode alloc dLatents failed: %v", err)
	}
	defer v.freeBuf(dLatents)

	if errH2D := v.Driver.MemcpyH2D(dLatents, core.Float32ToBytes(latents)); errH2D != nil {
		return nil, fmt.Errorf("Decode MemcpyH2D failed: %v", errH2D)
	}

	dNormRGB, errDecode := v.DecodeLatentsDev(ctx, dLatents, latentH, latentW)
	if errDecode != nil || dNormRGB == nil {
		return nil, fmt.Errorf("DecodeLatentsDev failed: %v", errDecode)
	}
	defer v.freeBuf(dNormRGB)

	if v.Stream != nil {
		_ = v.Driver.CommitDeferred(v.Stream)
	}

	outH, outW := latentH*8, latentW*8
	rgbBytes := make([]byte, 3*outH*outW*4)
	if errD2H := v.Driver.MemcpyD2H(rgbBytes, dNormRGB); errD2H != nil {
		return nil, fmt.Errorf("Decode MemcpyD2H failed: %v", errD2H)
	}

	return core.BytesToFloat32(rgbBytes), nil
}

// TODO: add comment
func (v *VAEDecoder2D) DecodeLatents(latents []float32, latentH, latentW int) ([]float32, error) {
	return v.Decode(context.Background(), latents, latentH, latentW)
}

// TODO: add comment
func (v *VAEDecoder2D) DecodeLatent(latents []float32, h, w int) (*image.ImageTensor, error) {
	rgb, err := v.Decode(context.Background(), latents, h, w)
	if err != nil {
		return nil, err
	}
	outH, outW := h*8, w*8
	return &image.ImageTensor{
		Data:     rgb,
		Height:   outH,
		Width:    outW,
		Channels: 3,
	}, nil
}

// TODO: add comment
func (v *VAEDecoder2D) GetResolvedForTest() *vaePreResolvedWeights {
	return v.initPreResolved()
}

// ReleaseCompiled frees the compiled decoder programs and their packed weights; the
// next decode rebuilds them.
func (v *VAEDecoder2D) ReleaseCompiled() {
	if v.Driver != nil {
		v.graphCache.release(v.Driver)
	}
}

// Close releases the compiled programs and the weights.
func (v *VAEDecoder2D) Close() error {
	v.ReleaseCompiled()
	if v.dBias05 != nil && v.Driver != nil {
		_ = v.Driver.Free(v.dBias05)
		v.dBias05 = nil
	}
	if v.dShift != nil && v.Driver != nil {
		_ = v.Driver.Free(v.dShift)
		v.dShift = nil
	}
	if v.Weights != nil {
		v.Weights.Free()
	}
	return nil
}

// TODO: add comment
func (v *VAEDecoder2D) ensureBias05() {
	if v.dBias05 != nil || v.Driver == nil {
		return
	}
	half := []float32{0.5, 0.5, 0.5}
	ptr, err := v.Driver.Alloc(int64(len(half)) * 4)
	if err != nil || ptr == nil {
		return
	}
	if werr := v.Driver.MemcpyH2D(ptr, core.Float32ToBytes(half)); werr != nil {
		_ = v.Driver.Free(ptr)
		return
	}
	v.dBias05 = ptr
}
