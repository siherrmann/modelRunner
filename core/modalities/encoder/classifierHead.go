package encoder

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"sync"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/prog"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// ClassifierHead is a small linear head on top of an encoder's [CLS]
// hidden state (after PoolerDevice) -- the shape
// transformers.BertForSequenceClassification uses for both cross-encoder
// rerankers (pair input, num_labels=1, the raw logit IS the relevance
// score) and single-input classifiers (e.g. a command-safety guard model,
// num_labels>=2). Deliberately NOT part of EncoderWeightsLayout/
// EmbeddingWeightsLayout: unlike the embedding table and transformer
// blocks, a classification head is task-specific, not shared foundation --
// a plain embedding checkpoint has none at all.
//
// Weights are dequantized via formats.DequantizeTensor (that path is
// generic across every checkpoint format this codebase supports) and then
// uploaded to the device ONCE at load time, matching every other weight in
// this codebase's load-once-run-many convention; ApplyDevice's own matmul+
// bias then runs entirely on-device even though it operates on a single
// [HiddenDim]-wide row per request, the same as PoolerDevice.
type ClassifierHead struct {
	HiddenDim int
	NumLabels int

	dClassifierW backend.DevicePtr // [NumLabels, HiddenDim]
	dClassifierB backend.DevicePtr // [NumLabels], nil if the checkpoint has no bias

	drv backend.GPUDriver

	// prog is the compiled head (matmul + bias on a program-owned input row), built on the first ApplyDevice.
	mu   sync.Mutex
	prog *prog.Compiled
	in   backend.DevicePtr
	out  backend.DevicePtr
}

// TODO: add comment
func LoadClassifierHead(drv backend.GPUDriver, extractor formats.LayerWeightExtractor, hiddenDim int) (*ClassifierHead, error) {
	wInfo, ok := extractor.GetTensorInfo("classifier_dense.weight")
	if !ok {
		return nil, fmt.Errorf("encoder: LoadClassifierHead: no classifier.weight tensor in this checkpoint")
	}
	if len(wInfo.Dims) != 2 || intconv.To[int](wInfo.Dims[1]) != hiddenDim {
		return nil, fmt.Errorf("encoder: LoadClassifierHead: classifier.weight has shape %v, expected [numLabels, %d]", wInfo.Dims, hiddenDim)
	}
	numLabels := intconv.To[int](wInfo.Dims[0])

	wBuf := make([]byte, numLabels*hiddenDim*4)
	if err := formats.DequantizeTensor(wInfo, wBuf); err != nil {
		return nil, fmt.Errorf("encoder: LoadClassifierHead: dequantize classifier.weight: %w", err)
	}
	dW, err := backend.AllocSlice(drv, bytesToF32Slice(wBuf))
	if err != nil {
		return nil, fmt.Errorf("encoder: LoadClassifierHead: upload classifier.weight: %w", err)
	}

	head := &ClassifierHead{
		HiddenDim:    hiddenDim,
		NumLabels:    numLabels,
		dClassifierW: dW,
		drv:          drv,
	}

	if bInfo, ok := extractor.GetTensorInfo("classifier_dense.bias"); ok {
		bBuf := make([]byte, numLabels*4)
		if err := formats.DequantizeTensor(bInfo, bBuf); err != nil {
			_ = drv.Free(dW)
			return nil, fmt.Errorf("encoder: LoadClassifierHead: dequantize classifier.bias: %w", err)
		}
		dB, err := backend.AllocSlice(drv, bytesToF32Slice(bBuf))
		if err != nil {
			_ = drv.Free(dW)
			return nil, fmt.Errorf("encoder: LoadClassifierHead: upload classifier.bias: %w", err)
		}
		head.dClassifierB = dB
	}

	return head, nil
}

// TODO: add comment
func (h *ClassifierHead) Close() {
	if h.drv == nil {
		return
	}
	h.prog.Release()
	h.prog = nil
	_ = h.drv.Free(h.dClassifierW)
	_ = h.drv.Free(h.dClassifierB)
}

// ApplyDevice runs the head on the pooled row [HiddenDim] and returns the logits [NumLabels] in a fresh device buffer. It
// takes ownership of dPooled (freed here). The head is one compiled program (matmul, bias) replayed per call.
func (h *ClassifierHead) ApplyDevice(ctx backend.DriverContext, eng backend.MathEngine, dPooled backend.DevicePtr) (backend.DevicePtr, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	inBytes, outBytes := int64(h.HiddenDim)*4, int64(h.NumLabels)*4
	if h.prog == nil {
		p := prog.NewPlan(eng, ctx)
		in, out := p.Input(inBytes), p.Input(outBytes)
		p.Call("MatMulCustom", in, h.dClassifierW, out, 1, h.NumLabels, h.HiddenDim, false, true)
		if h.dClassifierB != nil {
			p.Call("BiasAdd", out, h.dClassifierB, out, 1, h.NumLabels)
		}
		c, err := p.Build()
		if err != nil {
			_ = h.drv.Free(dPooled)
			return nil, fmt.Errorf("encoder: ClassifierHead.ApplyDevice: %w", err)
		}
		h.prog, h.in, h.out = c, in, out
	}
	err := h.drv.MemcpyD2D(h.prog.Ptr(h.in), 0, dPooled, 0, inBytes)
	_ = h.drv.Free(dPooled)
	if err != nil {
		return nil, fmt.Errorf("encoder: ClassifierHead.ApplyDevice: %w", err)
	}
	if err := h.prog.Run(); err != nil {
		return nil, fmt.Errorf("encoder: ClassifierHead.ApplyDevice: %w", err)
	}
	dOut, err := h.drv.Alloc(outBytes)
	if err != nil {
		return nil, err
	}
	if err := h.drv.MemcpyD2D(dOut, 0, h.prog.Ptr(h.out), 0, outBytes); err != nil {
		_ = h.drv.Free(dOut)
		return nil, fmt.Errorf("encoder: ClassifierHead.ApplyDevice: %w", err)
	}
	return dOut, nil
}
