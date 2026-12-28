package llm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// memhead.go (W13): the model side of the memory head (backend.MemoryHead). The head itself (gpuer/core/memhead) lives below llm; llm only
//   - hands every prefill tile's head input to BatchedExtras.PrefillSink (the write side), and
//   - lets BatchedExtras.MemHead correct the logits of every decode / verification row after the LM head (GenerateBatched).
// With both nil nothing runs and the call is byte-identical to one without the feature.

// HeadInfo describes the LM head of the loaded model: what a memory head must be built for.
type HeadInfo struct {
	Dim     int               // head input width (embedding width)
	Vocab   int               // rows of the logits (see headVocab)
	Softcap float32           // final logit softcap of the model (0 = none)
	Quant   backend.QuantType // quantisation of the LM-head matrix (valid after the first generate call, which resolves a tied head)
	Ptr     backend.DevicePtr // the LM-head matrix
}

// headVocab is how many rows of the LM head a call scores for a tokenizer of vocab tokens. A checkpoint that says how many of its rows are tokens is
// believed; of the others the first 256000 count.
func headVocab(cfg formats.ModelConfig, vocab int) int {
	if n := int(cfg.UnpaddedVocab); n > 0 {
		return min(n, vocab)
	}
	return min(vocab, 256000)
}

// HeadInfo returns the geometry of the model's LM head.
func (mr *ModelRunner) HeadInfo() HeadInfo {
	hi := HeadInfo{Quant: mr.lmHeadQuantType, Ptr: mr.lmHeadPtr}
	if mr.Extractor == nil {
		return hi
	}
	cfg := mr.Extractor.GetModelConfig()
	hi.Dim = int(cfg.EmbeddingDim)
	hi.Softcap = cfg.FinalLogitSoftcapping
	hi.Vocab = int(cfg.VocabularySize)
	if mr.Tokenizer != nil && mr.Tokenizer.VocabSize() > 0 {
		hi.Vocab = mr.Tokenizer.VocabSize()
	}
	hi.Vocab = headVocab(cfg, hi.Vocab)
	return hi
}

// prefillSinkTile computes the head input of the prefill tile just run (final RMSNorm, plus the head rotation of Hadamard checkpoints) with the same compiled program shape as the decode
// head (cached in progs by hidden address and row count) and hands it to the sink. lo is the first batch row of the tile, T the rows per sequence. The sink must not keep the buffer.
func (mr *ModelRunner) prefillSinkTile(driverCtx backend.DriverContext, eng backend.MathEngine, progs *backend.ProgramCache[headProgKey], hidden backend.DevicePtr, rows, T, lo, embDim int, normType backend.NormType, pos, tok []int32, sink backend.PrefillSink) error {
	if mr.finalNormPtr == nil && mr.hadamard == nil { // the stack ends in the head input
		return deliverSink(driverCtx, hidden, rows, T, lo, embDim, pos, tok, sink)
	}
	prog, err := progs.GetOr(headProgKey{hidden: hidden.Uintptr() + intconv.Wrap[uintptr](backend.PtrOffsetBytes(hidden)), rows: rows, part: headSink}, func() (*backend.Program, error) {
		r := backend.NewRec(eng, driverCtx)
		norm := r.Buf(int64(rows) * int64(embDim) * 4) // the first slot: sinkNormSlot
		if mr.finalNormPtr != nil {
			r.Call("RMSNorm", r.Ext(hidden), r.Ext(mr.finalNormPtr), norm, rows, embDim, 1e-6, normType)
		}
		if mr.hadamard != nil && mr.lmHeadQuantType == backend.QUANT_PQ_2_0 {
			mr.hadamard.record(r, norm, norm, rows, embDim, 1)
		}
		return r.Build(nil)
	})
	if err != nil {
		return err
	}
	if err := prog.Launch(); err != nil {
		return err
	}
	return deliverSink(driverCtx, prog.Ptr(sinkNormSlot), rows, T, lo, embDim, pos, tok, sink)
}

// deliverSink hands the rows of one prefill tile to the sink once the device is done with them.
func deliverSink(driverCtx backend.DriverContext, norm backend.DevicePtr, rows, T, lo, embDim int, pos, tok []int32, sink backend.PrefillSink) error {
	driver := driverCtx.Driver
	seq := make([]int, rows)
	for i := range seq {
		seq[i] = lo + i/max(T, 1)
	}
	if err := driver.CommitDeferred(driverCtx.Stream); err != nil {
		return err
	}
	if err := driver.SynchronizeDevice(); err != nil {
		return err
	}
	return sink.Prefill(driverCtx, norm, rows, embDim, seq, pos, tok)
}

// ClearPrefixCache drops the cached prefixes of earlier calls: a call that must see EVERY prefill row (the write side of the memory head, PrefillSink) clears it first, because
// a cached prefix is not prefilled again and the sink would never see its rows.
func (mr *ModelRunner) ClearPrefixCache() { mr.prefixKV.clear() }

// HeadLogits computes the logits [rows, HeadInfo().Vocab] of rows of head input h [rows, d] (the buffer a PrefillSink receives: final norm and head rotation done) with the
// model's own LM head, as one compiled program on the device. It is the scoring half of the memory head: a caller that teacher-forces a text through GenerateBatched with a
// PrefillSink gets the model's (and, after head.Apply, the corrected) distribution at every position. The logits are the raw head output (no final softcap, as in the decode
// path; memhead.TwoScale applies the softcap itself where it corrects a row).
func (mr *ModelRunner) HeadLogits(driverCtx backend.DriverContext, h, logits backend.DevicePtr, rows int) error {
	if mr.lmHeadPtr == nil {
		return fmt.Errorf("HeadLogits: the LM head is not resolved yet (run one generate call first)")
	}
	hi := mr.HeadInfo()
	eng := mr.Gpuer.Engine
	r := backend.NewRec(eng, driverCtx)
	r.Call("QuantizedMatMul", r.Ext(h), r.Ext(mr.lmHeadPtr), r.Ext(logits), rows, hi.Vocab, hi.Dim, false, false, mr.lmHeadQuantType)
	prog, err := r.Build(nil)
	if err != nil {
		return err
	}
	if err := prog.Launch(); err != nil {
		return err
	}
	if err := driverCtx.Driver.CommitDeferred(driverCtx.Stream); err != nil {
		return err
	}
	return driverCtx.Driver.SynchronizeDevice()
}
