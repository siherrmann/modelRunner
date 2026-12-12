package audio

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

// predictorLayerPacked is one predictor LSTM layer in the layout of the packed operations: the input projection weight in the
// engine's GEMM weight type, the summed bias b_ih + b_hh, and the transposed recurrent weight W_hh^T [H, 4H] (BiLSTMPacked, one direction).
type predictorLayerPacked struct {
	ih, bias, hhT backend.DevicePtr
}

type predictorPacked struct {
	layers [2]predictorLayerPacked
	wType  backend.QuantType
}

var (
	predictorPackedMu sync.Mutex
	predictorPackedBy = map[*NemotronPredictorWeights]*predictorPacked{}
)

// packedFor returns (building it once per weights object, on the device) the packed form of the predictor weights. The conversion
// (fp16 copy of W_ih, summed bias, transposed W_hh) is load-time work and runs as one recorded program.
func (w *NemotronPredictorWeights) packedFor(ctx core.GPUContext, eng backend.MathEngine, predHidden int) (*predictorPacked, error) {
	predictorPackedMu.Lock()
	defer predictorPackedMu.Unlock()
	if p, ok := predictorPackedBy[w]; ok {
		return p, nil
	}
	drv := ctx.Driver
	H := predHidden
	p := &predictorPacked{wType: eng.GemmWeightType()}
	b := prog.New(ctx)
	for l := 0; l < 2; l++ {
		lay := &p.layers[l]
		if w.IHWeight[l] == nil || w.HHWeight[l] == nil || w.IHBias[l] == nil || w.HHBias[l] == nil {
			return nil, fmt.Errorf("predictor layer %d weights missing", l)
		}
		if p.wType == backend.QUANT_FP_16 {
			h, err := drv.Alloc(int64(4*H*H) * 2)
			if err != nil {
				return nil, err
			}
			b.Call("ConvertF32ToF16", w.IHWeight[l], h, 4*H*H)
			lay.ih = h
		} else {
			lay.ih = w.IHWeight[l]
		}
		bias, err := drv.Alloc(int64(4*H) * 4)
		if err != nil {
			return nil, err
		}
		b.Scale(w.IHBias[l], bias, 4*H, 1.0)  // copy b_ih
		b.ResidualAdd(bias, w.HHBias[l], 4*H) // + b_hh
		lay.bias = bias
		t, err := drv.Alloc(int64(4*H*H) * 4)
		if err != nil {
			return nil, err
		}
		b.Transpose(w.HHWeight[l], t, []int{1, 1, 4 * H, H}, []int{0, 1, 3, 2})
		lay.hhT = t
	}
	if err := b.RunOnce(); err != nil {
		return nil, err
	}
	predictorPackedBy[w] = p
	return p, nil
}

// nemotronPredState is the recurrent state of the prediction network of one decode stream: hidden and cell vector of both LSTM
// layers. The network advances one token per call (nemotronPredictorAdvance) instead of re-running the whole history.
type nemotronPredState struct {
	h, c     [2]backend.DevicePtr // [predHidden] each, zero at the start of a stream
	hidden   backend.DevicePtr    // [predHidden] output of the last layer after the last token (owned copy)
	consumed int                  // history tokens already fed
}

func newNemotronPredState(ctx core.GPUContext, predHidden int) (*nemotronPredState, error) {
	s := &nemotronPredState{}
	for l := 0; l < 2; l++ {
		for _, p := range []*backend.DevicePtr{&s.h[l], &s.c[l]} {
			buf, err := ctx.AllocBuf(int64(predHidden) * 4)
			if err != nil {
				s.close(ctx)
				return nil, err
			}
			if err := ctx.Driver.MemcpyH2D(buf, make([]byte, predHidden*4)); err != nil {
				ctx.FreeBuf(buf)
				s.close(ctx)
				return nil, err
			}
			*p = buf
		}
	}
	return s, nil
}

func (s *nemotronPredState) close(ctx core.GPUContext) {
	if s == nil {
		return
	}
	for l := 0; l < 2; l++ {
		ctx.FreeBuf(s.h[l])
		ctx.FreeBuf(s.c[l])
		s.h[l], s.c[l] = nil, nil
	}
	ctx.FreeBuf(s.hidden)
	s.hidden = nil
}

// recPredictorStep records one token of the two-layer prediction LSTM: embedding lookup, then per layer the input projection of the
// single row (GemmBiasAct, b_ih + b_hh folded in) and LSTMStep on the layer's state. It returns the new states (h0, c0, h1, c1);
// h1 is the prediction network output.
func recPredictorStep(r *rec, packed *predictorPacked, w *NemotronPredictorWeights, dID backend.DevicePtr, state [4]backend.DevicePtr, predHidden int) (out [4]backend.DevicePtr, err error) {
	dEmbed, err := r.alloc(int64(predHidden * 4))
	if err != nil {
		return out, fmt.Errorf("predictor embed alloc failed: %w", err)
	}
	r.b.Call("BatchEmbeddingLookup", w.EmbedW, dEmbed, dID, 1, predHidden, backend.QUANT_FP_32, float32(1.0))
	dGx, err := r.alloc(int64(4 * predHidden * 4))
	if err != nil {
		return out, fmt.Errorf("predictor gate alloc failed: %w", err)
	}
	in := dEmbed
	for l := 0; l < 2; l++ {
		lay := packed.layers[l]
		hOut, err := r.alloc(int64(predHidden * 4))
		if err != nil {
			return out, err
		}
		cOut, err := r.alloc(int64(predHidden * 4))
		if err != nil {
			return out, err
		}
		r.b.Call("GemmBiasAct", in, lay.ih, lay.bias, dGx, 1, predHidden, 4*predHidden, backend.ACT_NONE, packed.wType)
		r.b.Call("LSTMStep", dGx, lay.hhT, state[2*l], state[2*l+1], hOut, cOut, predHidden)
		out[2*l], out[2*l+1] = hOut, cOut
		in = hOut
	}
	return out, nil
}

// nemotronPredictorAdvance feeds the not yet consumed tokens of history to the prediction network, one compiled program per token
// (a single program for all tokens: the token id and the state are its inputs), and leaves the last layer's output in s.hidden.
func nemotronPredictorAdvance(ctx core.GPUContext, s *nemotronPredState, history []int32, w *NemotronPredictorWeights, predHidden int) error {
	engine := getMathEngine(ctx)
	if engine == nil {
		return fmt.Errorf("MathEngine unavailable")
	}
	if len(history) == 0 {
		return fmt.Errorf("NemotronPredictorStep: empty history")
	}
	packed, err := w.packedFor(ctx, engine, predHidden)
	if err != nil {
		return fmt.Errorf("predictor weights: %w", err)
	}
	c, err := compiled(ctx, w, "predictorStep", []int{predHidden}, func(r *rec) (*cprog, error) {
		dID, err := r.alloc(4)
		if err != nil {
			return nil, err
		}
		ins := []backend.DevicePtr{dID}
		var st [4]backend.DevicePtr
		for i := range st {
			if st[i], err = r.alloc(int64(predHidden * 4)); err != nil {
				return nil, err
			}
			ins = append(ins, st[i])
		}
		out, err := recPredictorStep(r, packed, w, dID, st, predHidden)
		if err != nil {
			return nil, err
		}
		return r.finish(ins, out[:])
	})
	if err != nil {
		return err
	}
	for ; s.consumed < len(history); s.consumed++ {
		if err := c.write(ctx, 0, int32Bytes([]int32{history[s.consumed]})); err != nil {
			return err
		}
		state := []backend.DevicePtr{s.h[0], s.c[0], s.h[1], s.c[1]}
		for i, p := range state {
			if err := ctx.Driver.MemcpyD2DAsync(c.in[1+i], 0, p, 0, int64(predHidden*4), ctx.Stream); err != nil {
				return err
			}
		}
		if err := c.prog.Launch(); err != nil {
			return err
		}
		for i, p := range state {
			if err := c.copyOut(ctx, i, p, 0, int64(predHidden*4)); err != nil {
				return err
			}
		}
	}
	// the output of the last layer is h1 (state slot 2)
	if s.hidden == nil {
		if s.hidden, err = ctx.AllocBuf(int64(predHidden * 4)); err != nil {
			return err
		}
	}
	return ctx.Driver.MemcpyD2DAsync(s.hidden, 0, s.h[1], 0, int64(predHidden*4), ctx.Stream)
}

// NemotronPredictorStep runs the two-layer prediction LSTM over the whole token history and returns the last hidden state as a
// fresh buffer (the decode loop keeps a nemotronPredState and feeds only the new token instead).
func NemotronPredictorStep(ctx core.GPUContext, history []int32, w *NemotronPredictorWeights, predHidden int) (backend.DevicePtr, error) {
	if getMathEngine(ctx) == nil {
		return nil, fmt.Errorf("MathEngine unavailable")
	}
	s, err := newNemotronPredState(ctx, predHidden)
	if err != nil {
		return nil, err
	}
	defer s.close(ctx)
	if err := nemotronPredictorAdvance(ctx, s, history, w, predHidden); err != nil {
		return nil, err
	}
	out := s.hidden
	s.hidden = nil
	return out, nil
}

// releasePredictorPacked frees the device buffers packedFor built for w (fp16 input projection copy, summed bias, transposed
// recurrent weight) and forgets them. Buffers that alias the original weights are left to the caller's own release of w.
func releasePredictorPacked(drv backend.GPUDriver, w *NemotronPredictorWeights) error {
	predictorPackedMu.Lock()
	p, ok := predictorPackedBy[w]
	delete(predictorPackedBy, w)
	predictorPackedMu.Unlock()
	if !ok {
		return nil
	}
	var firstErr error
	free := func(ptr backend.DevicePtr) {
		if ptr == nil {
			return
		}
		if err := drv.Free(ptr); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	for l := range p.layers {
		lay := p.layers[l]
		if lay.ih != w.IHWeight[l] {
			free(lay.ih)
		}
		free(lay.bias)
		free(lay.hhT)
	}
	return firstErr
}
