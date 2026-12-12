package encoder

import "github.com/siherrmann/gpuer/backend"

// FastLayer is a read-only view of one encoder layer's device weights (fp32, [out, in] row-major), for the packed batched
// forward pass of modalities/extract (W21). It adds no behaviour to the encoder itself.
type FastLayer struct {
	Wq, Bq, Wk, Bk, Wv, Bv, Wo, Bo backend.DevicePtr // [hidden,hidden] / [hidden]
	AttnNormW, AttnNormB           backend.DevicePtr
	FFN1W, FFN1B                   backend.DevicePtr // [inter, hidden] / [inter]
	FFN2W, FFN2B                   backend.DevicePtr // [hidden, inter] / [hidden]
	FFNNormW, FFNNormB             backend.DevicePtr
}

// FastView is a read-only view of a loaded DeBERTa-style encoder (relative attention, no position-biased input).
type FastView struct {
	Hidden, Inter, Heads, HeadDim int
	Vocab                         int
	WordTable                     backend.DevicePtr // [vocab, hidden]
	EmbNormW, EmbNormB            backend.DevicePtr
	EmbEPS, LayerEPS              float32
	Layers                        []FastLayer
	RelEmb                        backend.DevicePtr // layer-normed relative embeddings [2*RelSize, hidden] (nil if not relative)
	RelSize                       int
	PositionBuckets               int
	MaxRelPositions               int
	C2P, P2C                      bool
	Relative                      bool
	PositionBiased                bool
	HasTokenType                  bool
}

// FastView returns the view. The pointers belong to the model and stay valid until Close.
func (m *LoadedModel) FastView() FastView {
	el := m.embLayout
	h := el.HiddenDim
	v := FastView{
		Hidden: h, Vocab: el.VocabSize,
		WordTable: m.dEmb.Offset(el.WordEmbdOffset, int64(el.VocabSize)*int64(h)*4),
		EmbNormW:  m.dEmb.Offset(el.EmbdNormWeightOffset, int64(h)*4),
		EmbNormB:  m.dEmb.Offset(el.EmbdNormBiasOffset, int64(h)*4),
		EmbEPS:    el.LayerNormEPS,
		RelEmb:    m.dRelEmbeddingsNormed, RelSize: m.relEbdSize,
		PositionBuckets: int(m.cfg.PositionBuckets), MaxRelPositions: m.maxRelativePositions,
		C2P: m.cfg.PosAttTypeC2P, P2C: m.cfg.PosAttTypeP2C, Relative: m.cfg.RelativeAttention,
		PositionBiased: m.cfg.Architecture != "deberta" || m.cfg.PositionBiasedInput,
		HasTokenType:   el.TokenTypeEmbdOffset >= 0,
	}
	for l, lay := range m.layerLayouts {
		dw := m.dLayers[l]
		w := func(off int64, elems int64) backend.DevicePtr { // an absent tensor (offset < 0, e.g. a bias-free checkpoint) is a nil pointer
			if off < 0 {
				return nil
			}
			return dw.Offset(off, elems*4)
		}
		hd, in := int64(lay.HiddenDim), int64(lay.IntermediateDim)
		v.Heads, v.HeadDim, v.Inter, v.LayerEPS = lay.NumHeads, lay.HeadDim, lay.IntermediateDim, lay.LayerNormEPS
		v.Layers = append(v.Layers, FastLayer{
			Wq: w(lay.WqOffset, hd*hd), Bq: w(lay.WqBiasOffset, hd),
			Wk: w(lay.WkOffset, hd*hd), Bk: w(lay.WkBiasOffset, hd),
			Wv: w(lay.WvOffset, hd*hd), Bv: w(lay.WvBiasOffset, hd),
			Wo: w(lay.WoOffset, hd*hd), Bo: w(lay.WoBiasOffset, hd),
			AttnNormW: w(lay.AttnOutputNormWeightOffset, hd), AttnNormB: w(lay.AttnOutputNormBiasOffset, hd),
			FFN1W: w(lay.FFNIntermediateOffset, in*hd), FFN1B: w(lay.FFNIntermediateBiasOffset, in),
			FFN2W: w(lay.FFNDownOffset, hd*in), FFN2B: w(lay.FFNDownBiasOffset, hd),
			FFNNormW: w(lay.FFNOutputNormWeightOffset, hd), FFNNormB: w(lay.FFNOutputNormBiasOffset, hd),
		})
	}
	return v
}
