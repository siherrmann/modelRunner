package llm

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/siherrmann/modelrunner/core/formats"
)

// inklingExpertGeometry is expertUnitGeometry for the Inkling 2 family: every unit holds gate, up and down as Q4_1
// matrices of FF*H values each, whatever format the checkpoint stores them in.
func inklingExpertGeometry(ex formats.LayerWeightExtractor, cfg formats.ModelConfig) (int64, error) {
	h, ff, e := int(cfg.EmbeddingDim), int(cfg.RoutedExpertFF), int(cfg.RoutedExperts)
	if h%32 != 0 || ff%32 != 0 || h == 0 || ff == 0 || e == 0 {
		return 0, fmt.Errorf("inkling2: experts need H (%d) and FF (%d) to be whole Q4_1 blocks", h, ff)
	}
	for l := 0; l < int(cfg.BlockCount); l++ {
		gu, ok1 := ex.GetTensorInfo(fmt.Sprintf("blk.%d.ffn_gate_up_exps.weight", l))
		dn, ok2 := ex.GetTensorInfo(fmt.Sprintf("blk.%d.ffn_down_exps.weight", l))
		if !ok1 || !ok2 {
			return 0, fmt.Errorf("inkling2: layer %d: ffn_gate_up_exps / ffn_down_exps are missing", l)
		}
		if tensorElems(gu) != e*2*ff*h || tensorElems(dn) != e*ff*h {
			return 0, fmt.Errorf("inkling2: layer %d: expert tensors hold %d / %d values, want %d / %d", l, tensorElems(gu), tensorElems(dn), e*2*ff*h, e*ff*h)
		}
	}
	return formats.Q4_1BytesForElemCount(ff * h), nil
}

// fillLayerInkling builds layer l's unit slab: expert e's gate (rows 0..FF-1 of its fused gate|up matrix), up (rows
// FF..2FF-1) and down matrices at e*unitBytes + {0, matBytes, 2*matBytes}, requantized to Q4_1 unless the checkpoint
// already stores Q4_1. Experts are converted in parallel.
func (s *expertStore) fillLayerInkling(ex formats.LayerWeightExtractor, l int, dst []byte) error {
	gu, _ := ex.GetTensorInfo(fmt.Sprintf("blk.%d.ffn_gate_up_exps.weight", l))
	dn, _ := ex.GetTensorInfo(fmt.Sprintf("blk.%d.ffn_down_exps.weight", l))
	E, mb, ub := s.experts, s.matBytes, s.unitBytes
	if len(gu.Data)%E != 0 || len(dn.Data)%E != 0 {
		return fmt.Errorf("inkling2: layer %d: expert tensors do not split into %d experts", l, E)
	}
	guPer, dnPer := len(gu.Data)/E, len(dn.Data)/E
	vals := s.expertFF * s.hidden
	var firstErr error
	var mu sync.Mutex
	fail := func(err error) {
		mu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		mu.Unlock()
	}
	work := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < max(1, runtime.NumCPU()); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			f32 := make([]float32, 2*vals)
			raw := make([]byte, 2*vals*4)
			for e := range work {
				unit := dst[int64(e)*ub : int64(e+1)*ub]
				if err := inklingExpertQ4_1(gu, gu.Data[e*guPer:(e+1)*guPer], 2*vals, unit[:2*mb], f32, raw); err != nil {
					fail(fmt.Errorf("inkling2: layer %d expert %d gate/up: %w", l, e, err))
					continue
				}
				if err := inklingExpertQ4_1(dn, dn.Data[e*dnPer:(e+1)*dnPer], vals, unit[2*mb:3*mb], f32, raw); err != nil {
					fail(fmt.Errorf("inkling2: layer %d expert %d down: %w", l, e, err))
				}
			}
		}()
	}
	for e := 0; e < E; e++ {
		work <- e
	}
	close(work)
	wg.Wait()
	return firstErr
}

// inklingExpertQ4_1 converts the n values of one expert matrix (src, in the tensor's ggml format) to Q4_1 in dst.
// Gate|up stays one contiguous [2*FF][H] matrix, which is exactly gate|up as two Q4_1 matrices back to back.
func inklingExpertQ4_1(t formats.TensorInfo, src []byte, n int, dst []byte, f32 []float32, raw []byte) error {
	if t.Type == 3 {
		if len(src) != len(dst) {
			return fmt.Errorf("Q4_1 expert is %d bytes, the unit expects %d", len(src), len(dst))
		}
		copy(dst, src)
		return nil
	}
	one := t
	one.Data = src
	b := raw[:n*4]
	if err := formats.DequantizeTensor(one, b); err != nil {
		return err
	}
	v := f32[:n]
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return formats.QuantizeF32ToQ4_1Blocks(v, dst)
}
