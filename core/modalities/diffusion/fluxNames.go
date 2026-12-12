package diffusion

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// FLUX tensor names. GGUF conversions of FLUX (city96/FLUX.1-schnell-gguf and
// every ComfyUI-GGUF compatible file) keep the original black-forest-labs layout,
// not the diffusers one:
//
//	img_in, txt_in, time_in.{in,out}_layer, vector_in.{in,out}_layer,
//	double_blocks.N.{img,txt}_{mod.lin, attn.qkv, attn.proj, attn.norm.query_norm.scale,
//	                  attn.norm.key_norm.scale, mlp.0, mlp.2},
//	single_blocks.N.{modulation.lin, linear1, linear2, norm.query_norm.scale, norm.key_norm.scale},
//	final_layer.{adaLN_modulation.1, linear}
//
// The qkv tensors are fused: rows [0, dim) are the queries, [dim, 2 dim) the keys
// and [2 dim, 3 dim) the values, each laid out head-major (head h owns the rows
// h*headDim ... (h+1)*headDim). single_blocks.N.linear1 fuses the same qkv with
// the MLP input projection (3 dim + mlp rows), and linear2 consumes
// [attention | mlp] (dim + mlp columns).

// fluxWeightsFromGGUF resolves the transformer weights of a BFL-layout FLUX GGUF
// checkpoint. Every problem of the checkpoint (missing tensors, tensors of the
// wrong shape, encodings without a compiled kernel) is collected into one error.
func fluxWeightsFromGGUF(base *core.BaseModelRunner, r *gguf.Reader, cfg FluxConfig) (*graphs.FluxWeights, *ggufWeights, error) {
	s := cfg.Spec
	dim := s.Dim()
	w := newGGUFWeights(base, r)

	stream := func(prefix string) graphs.FluxStream {
		return graphs.FluxStream{
			Mod:   w.linear(prefix+"_mod.lin", dim, 6*dim, true),
			QKV:   w.linear(prefix+"_attn.qkv", dim, 3*dim, true),
			QNorm: w.f32(prefix+"_attn.norm.query_norm.scale", s.HeadDim),
			KNorm: w.f32(prefix+"_attn.norm.key_norm.scale", s.HeadDim),
			Proj:  w.linear(prefix+"_attn.proj", dim, dim, true),
			MLP0:  w.linear(prefix+"_mlp.0", dim, s.MLPHidden, true),
			MLP2:  w.linear(prefix+"_mlp.2", s.MLPHidden, dim, true),
		}
	}

	fw := &graphs.FluxWeights{
		ImgIn:       w.linear("img_in", s.InChannels, dim, true),
		TxtIn:       w.linear("txt_in", s.JointDim, dim, true),
		TimeIn0:     w.linear("time_in.in_layer", s.TimeDim, dim, true),
		TimeIn1:     w.linear("time_in.out_layer", dim, dim, true),
		VecIn0:      w.linear("vector_in.in_layer", s.PooledDim, dim, true),
		VecIn1:      w.linear("vector_in.out_layer", dim, dim, true),
		FinalMod:    w.linear("final_layer.adaLN_modulation.1", dim, 2*dim, true),
		FinalLinear: w.linear("final_layer.linear", dim, s.InChannels, true),
	}
	for i := 0; i < cfg.DoubleLayers; i++ {
		p := fmt.Sprintf("double_blocks.%d.", i)
		fw.Double = append(fw.Double, graphs.FluxDoubleBlock{Img: stream(p + "img"), Txt: stream(p + "txt")})
	}
	for i := 0; i < cfg.SingleLayers; i++ {
		p := fmt.Sprintf("single_blocks.%d.", i)
		fw.Single = append(fw.Single, graphs.FluxSingleBlock{
			Mod:     w.linear(p+"modulation.lin", dim, 3*dim, true),
			Linear1: w.linear(p+"linear1", dim, 3*dim+s.MLPHidden, true),
			Linear2: w.linear(p+"linear2", dim+s.MLPHidden, dim, true),
			QNorm:   w.f32(p+"norm.query_norm.scale", s.HeadDim),
			KNorm:   w.f32(p+"norm.key_norm.scale", s.HeadDim),
		})
	}
	if err := w.err("flux checkpoint"); err != nil {
		return nil, nil, err
	}
	return fw, w, nil
}
