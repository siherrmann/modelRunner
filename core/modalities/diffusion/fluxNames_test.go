package diffusion

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

func TestFluxWeightsFromGGUF(t *testing.T) {
	cfg := tinyFluxConfig()
	dim := cfg.Spec.Dim()

	t.Run("every block and embedding is resolved in its own encoding", func(t *testing.T) {
		ft := newFluxTiny(t, cfg, 1, nil)
		fw, gw, err := fluxWeightsFromGGUF(newCPUBase(t), ft.reader, cfg)
		require.NoError(t, err)
		require.NotNil(t, gw)
		require.Len(t, fw.Double, cfg.DoubleLayers)
		require.Len(t, fw.Single, cfg.SingleLayers)

		qkv := fw.Double[0].Img.QKV
		assert.Equal(t, gprogram.QUANT_Q_4_0, qkv.W.Quant, "the fused qkv matrix stays Q4_0")
		_, raw := qkv.W.W.(*core.LazyRawWeight)
		assert.True(t, raw, "quantised matrices are uploaded byte for byte")
		rowBytes, err := graphs.QuantRowBytes(gprogram.QUANT_Q_4_0, dim)
		require.NoError(t, err)
		assert.Equal(t, int64(3*dim*rowBytes), qkv.W.W.Size(), "queries, keys and values are stacked: 3 x dim rows")
		assert.Equal(t, int64(3*dim*4), qkv.B.Size(), "the fused bias is float32 [3 dim]")

		assert.Equal(t, int64(dim*cfg.Spec.JointDim*4), fw.TxtIn.W.W.Size(), "an f16 matrix is converted to float32")
		assert.Equal(t, gprogram.QUANT_FP_32, fw.TxtIn.W.Quant)
		assert.Equal(t, gprogram.QUANT_FP_32, fw.ImgIn.W.Quant)
		assert.Equal(t, gprogram.QUANT_FP_32, fw.FinalLinear.W.Quant)
		assert.Equal(t, gprogram.QUANT_Q_4_0, fw.FinalMod.W.Quant)
		assert.Equal(t, int64(2*dim*4), fw.FinalMod.B.Size())

		assert.Equal(t, int64(cfg.Spec.HeadDim*4), fw.Double[1].Txt.QNorm.Size())
		assert.Equal(t, int64(cfg.Spec.HeadDim*4), fw.Double[1].Txt.KNorm.Size())
		assert.Equal(t, int64(cfg.Spec.HeadDim*4), fw.Single[1].QNorm.Size())

		l1 := fw.Single[0].Linear1
		assert.Equal(t, int64((3*dim+cfg.Spec.MLPHidden)*rowBytes), l1.W.W.Size(), "linear1 fuses qkv and the MLP input")
		l2 := fw.Single[0].Linear2
		rb2, err := graphs.QuantRowBytes(gprogram.QUANT_Q_4_0, dim+cfg.Spec.MLPHidden)
		require.NoError(t, err)
		assert.Equal(t, int64(dim*rb2), l2.W.W.Size(), "linear2 reads [attention | mlp]")

		assert.Equal(t, int64(6*dim*4), fw.Double[0].Txt.Mod.B.Size())
		assert.Equal(t, int64(3*dim*4), fw.Single[0].Mod.B.Size())
	})

	t.Run("a tensor that is not in the checkpoint is reported by name, all of them at once", func(t *testing.T) {
		ft := newFluxTiny(t, cfg, 1, func(ts map[string]tinyTensor) {
			delete(ts, "double_blocks.1.img_attn.qkv.weight")
			delete(ts, "single_blocks.1.norm.key_norm.scale")
			delete(ts, "final_layer.linear.bias")
		})
		_, _, err := fluxWeightsFromGGUF(newCPUBase(t), ft.reader, cfg)
		require.Error(t, err)
		assert.ErrorContains(t, err, "double_blocks.1.img_attn.qkv.weight")
		assert.ErrorContains(t, err, "single_blocks.1.norm.key_norm.scale")
		assert.ErrorContains(t, err, "final_layer.linear.bias")
	})

	t.Run("a configuration with more blocks than the checkpoint reports the missing blocks", func(t *testing.T) {
		ft := newFluxTiny(t, cfg, 1, nil)
		big := cfg
		big.DoubleLayers = 3
		big.SingleLayers = 4
		_, _, err := fluxWeightsFromGGUF(newCPUBase(t), ft.reader, big)
		require.Error(t, err)
		assert.ErrorContains(t, err, "double_blocks.2.img_mod.lin.weight")
		assert.ErrorContains(t, err, "single_blocks.3.linear1.weight")
	})

	t.Run("a tensor of the wrong shape is reported", func(t *testing.T) {
		ft := newFluxTiny(t, cfg, 1, func(ts map[string]tinyTensor) {
			ts["double_blocks.0.txt_attn.qkv.weight"] = q4_0Tensor("double_blocks.0.txt_attn.qkv.weight", []uint64{uint64(dim), uint64(dim)}, make([]float32, dim*dim))
		})
		_, _, err := fluxWeightsFromGGUF(newCPUBase(t), ft.reader, cfg)
		require.Error(t, err)
		assert.ErrorContains(t, err, "double_blocks.0.txt_attn.qkv.weight")
		assert.ErrorContains(t, err, "in, out")
	})

	t.Run("a matrix in an encoding without a compiled kernel names the type", func(t *testing.T) {
		ft := newFluxTiny(t, cfg, 1, func(ts map[string]tinyTensor) {
			n := dim * dim
			ts["single_blocks.0.modulation.lin.weight"] = tinyTensor{name: "single_blocks.0.modulation.lin.weight",
				dims: []uint64{uint64(dim), uint64(3 * dim)}, typ: 3, raw: make([]byte, 3*n/32*20)}
		})
		_, _, err := fluxWeightsFromGGUF(newCPUBase(t), ft.reader, cfg)
		require.Error(t, err)
		assert.ErrorContains(t, err, "single_blocks.0.modulation.lin.weight")
		assert.ErrorContains(t, err, "Q4_1")
	})

	t.Run("a norm scale of the wrong length is reported", func(t *testing.T) {
		ft := newFluxTiny(t, cfg, 1, func(ts map[string]tinyTensor) {
			ts["double_blocks.0.img_attn.norm.query_norm.scale"] = f32Tensor("double_blocks.0.img_attn.norm.query_norm.scale", []uint64{3}, []float32{1, 1, 1})
		})
		_, _, err := fluxWeightsFromGGUF(newCPUBase(t), ft.reader, cfg)
		require.Error(t, err)
		assert.ErrorContains(t, err, "has 3 elements")
	})
}
