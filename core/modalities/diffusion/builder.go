package diffusion

import (
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/model"
)

// PipelineBuilder construct components dynamically using ModelSpec and KeyResolver.
type PipelineBuilder struct {
	Base     *core.BaseModelRunner
	Reader   *gguf.Reader
	Spec     *model.ModelSpec
	Resolver *resolver.Resolver
}

// TODO: add comment
func NewPipelineBuilder(base *core.BaseModelRunner, reader *gguf.Reader, mSpec *model.ModelSpec) *PipelineBuilder {
	if mSpec == nil {
		mSpec = model.PresetSD15()
	}
	var res *resolver.Resolver
	if reader != nil {
		res = resolver.NewResolver(reader)
	}
	return &PipelineBuilder{
		Base:     base,
		Reader:   reader,
		Spec:     mSpec,
		Resolver: res,
	}
}

// TODO: add comment
func (b *PipelineBuilder) BuildCLIPTextEncoder() *CLIPTextEncoder {
	c := NewCLIPTextEncoder(b.Base, b.Reader)
	c.Spec = b.Spec
	c.Resolver = b.Resolver
	c.Weights = core.NewWeightManager(b.Base, b.Reader, b.Resolver)
	return c
}

// TODO: add comment
func (b *PipelineBuilder) BuildVAEDecoder() *VAEDecoder2D {
	v := NewVAEConvDecoder(b.Base, b.Reader)
	v.Spec = b.Spec
	v.Resolver = b.Resolver
	v.Weights = core.NewWeightManager(b.Base, b.Reader, b.Resolver)
	return v
}

// TODO: add comment
func (b *PipelineBuilder) BuildUNetDenoisingRunner() *UNetDenoisingRunner {
	u := NewUNetDenoisingRunner(b.Base, b.Reader)
	u.Spec = b.Spec
	u.Resolver = b.Resolver
	u.Weights = core.NewWeightManager(b.Base, b.Reader, b.Resolver)
	return u
}
