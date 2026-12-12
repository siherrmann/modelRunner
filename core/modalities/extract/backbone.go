package extract

import (
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

// backbone is the token encoder in front of the GLiNER heads: it tokenises words and labels and builds the packed, padding-free
// encoder that the batch path runs. Two implementations exist: the DeBERTa-v2/v3 encoder of modalities/encoder (gliner_small,
// gliner_multi) and the mT5 encoder of the gliner-x family (t5backbone.go). Everything downstream (projection, LSTM, span
// representations, scoring) is shared and identical.
type backbone interface {
	ctx() backend.DriverContext
	engine() backend.MathEngine
	driver() backend.GPUDriver
	tokenizeRaw(text string) ([]int32, error)
	// clsID is the token the prompt starts with, -1 if it starts directly with the first label marker (T5 style).
	clsID() int32
	// sepID is the token that ends the prompt (SEP for DeBERTa, </s> for T5).
	sepID() int32
	newEncoder(rt *batchRT) (packedEncoder, error)
	close()
}

// debertaBackbone adapts the shared DeBERTa encoder (modalities/encoder).
type debertaBackbone struct{ m *encoder.LoadedModel }

func (b *debertaBackbone) ctx() backend.DriverContext            { return b.m.Ctx() }
func (b *debertaBackbone) engine() backend.MathEngine            { return b.m.Engine() }
func (b *debertaBackbone) driver() backend.GPUDriver             { return b.m.Driver() }
func (b *debertaBackbone) tokenizeRaw(s string) ([]int32, error) { return b.m.TokenizeRaw(s) }
func (b *debertaBackbone) clsID() int32                          { return b.m.ClsID() }
func (b *debertaBackbone) sepID() int32                          { return b.m.SepID() }
func (b *debertaBackbone) close()                                { b.m.Close() }
func (b *debertaBackbone) newEncoder(rt *batchRT) (packedEncoder, error) {
	e, err := rt.newBatchEnc(b.m)
	if err != nil {
		return nil, err
	}
	return e, nil
}
