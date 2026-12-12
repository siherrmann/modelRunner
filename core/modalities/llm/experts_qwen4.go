package llm

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// qwen4TierSource is a checkpoint that stores the routed experts in the ternary tier formats (the TernaryNet GGUF,
// gguf.Qwen4Exp): each expert's gate/up and down in T3_2 or P5_1, copied into backend.MoETierUnit units as they are.
type qwen4TierSource interface {
	Expert(l, e int) (gguf.Qwen4ExpExpert, error)
}

// qwen4TierGeometry is the largest matrix and the largest unit any combination of the tier formats needs for the
// expert shape of cfg: every unit gets a slot of that size.
func qwen4TierGeometry(cfg formats.ModelConfig) (matBytes, unitBytes int64, err error) {
	h, ff := int(cfg.EmbeddingDim), int(cfg.RoutedExpertFF)
	for _, gu := range backend.MoETierFormats {
		for _, dn := range backend.MoETierFormats {
			_, size, err := backend.MoETierUnit(gu, dn, h, ff)
			if err != nil {
				return 0, 0, fmt.Errorf("qwen4: tiered experts: %w", err)
			}
			m, _ := backend.MoETierMatBytes(gu, ff, h)
			matBytes, unitBytes = max(matBytes, m), max(unitBytes, size)
		}
	}
	return matBytes, unitBytes, nil
}

// quant is the VM format of the store's units: the tier units of a ternary checkpoint, else Q4_1.
func (s *expertStore) quant() gprogram.VMQuantType {
	if s.tier != nil {
		return gprogram.QUANT_MOE_TIER
	}
	return gprogram.QUANT_Q_4_1
}

// fillLayerQwen4Tier builds layer l's unit slab from the tier source: expert e's unit (header, gate, up, down) at
// e*unitBytes, the rest of its slot zero.
func (s *expertStore) fillLayerQwen4Tier(l int, dst []byte) error {
	for e := 0; e < s.experts; e++ {
		x, err := s.tier.Expert(l, e)
		if err != nil {
			return err
		}
		gu, dn := backend.QuantType(x.GateUpType), backend.QuantType(x.DownType)
		hdr, size, err := backend.MoETierUnit(gu, dn, s.hidden, s.expertFF)
		if err != nil {
			return fmt.Errorf("qwen4: layer %d expert %d: %w", l, e, err)
		}
		guBytes, _ := backend.MoETierMatBytes(gu, s.expertFF, s.hidden)
		dnBytes, _ := backend.MoETierMatBytes(dn, s.hidden, s.expertFF)
		if int64(len(x.Gate)) != guBytes || int64(len(x.Up)) != guBytes || int64(len(x.Down)) != dnBytes || size > s.unitBytes {
			return fmt.Errorf("qwen4: layer %d expert %d: matrices of %d/%d/%d bytes do not make a unit of its formats", l, e, len(x.Gate), len(x.Up), len(x.Down))
		}
		unit := dst[int64(e)*s.unitBytes : int64(e+1)*s.unitBytes]
		n := copy(unit, hdr[:])
		n += copy(unit[n:], x.Gate)
		n += copy(unit[n:], x.Up)
		n += copy(unit[n:], x.Down)
		clear(unit[n:])
	}
	return nil
}

// qwen4ExpertGeometry is expertUnitGeometry for the Qwen4 family: every unit holds gate, up and down as Q4_1 matrices
// of FF*H values each, requantized from the checkpoint's per-expert tensors (FP8 with block scales, or bf16).
func qwen4ExpertGeometry(ex formats.LayerWeightExtractor, cfg formats.ModelConfig) (int64, error) {
	h, ff, e := int(cfg.EmbeddingDim), int(cfg.RoutedExpertFF), int(cfg.RoutedExperts)
	if h%32 != 0 || ff%32 != 0 || h == 0 || ff == 0 || e == 0 {
		return 0, fmt.Errorf("qwen4: experts need H (%d) and FF (%d) to be whole Q4_1 blocks", h, ff)
	}
	for l := 0; l < int(cfg.BlockCount); l++ {
		for _, p := range []string{"gate_proj", "up_proj", "down_proj"} {
			for _, x := range []int{0, e - 1} {
				t, ok := ex.GetTensorInfo(qwen4ExpertName(l, x, p))
				if !ok {
					return 0, fmt.Errorf("qwen4: layer %d expert %d: %s is missing", l, x, p)
				}
				if tensorElems(t) != ff*h {
					return 0, fmt.Errorf("qwen4: layer %d expert %d: %s holds %d values, want %d", l, x, p, tensorElems(t), ff*h)
				}
			}
		}
	}
	return formats.Q4_1BytesForElemCount(ff * h), nil
}

// qwen4ExpertName is the checkpoint name of one projection of routed expert e of layer l.
func qwen4ExpertName(l, e int, proj string) string {
	return qwen4LayerName(l, fmt.Sprintf("mlp.experts.%d.%s.weight", e, proj))
}

// fillLayerQwen4 builds layer l's unit slab: expert e's gate, up and down matrices at e*unitBytes + {0, matBytes,
// 2*matBytes}, requantized to Q4_1 (experts converted in parallel), or the tier units of a ternary checkpoint.
func (s *expertStore) fillLayerQwen4(ex formats.LayerWeightExtractor, l int, dst []byte) error {
	if s.tier != nil {
		return s.fillLayerQwen4Tier(l, dst)
	}
	n := s.expertFF * s.hidden
	var firstErr error
	var mu sync.Mutex
	work := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < max(1, runtime.NumCPU()); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for e := range work {
				unit := dst[int64(e)*s.unitBytes : int64(e+1)*s.unitBytes]
				for i, p := range []string{"gate_proj", "up_proj", "down_proj"} {
					v, err := qwen4Read(ex, qwen4ExpertName(l, e, p), n)
					if err == nil {
						err = formats.QuantizeF32ToQ4_1Blocks(v, unit[int64(i)*s.matBytes:int64(i+1)*s.matBytes])
					}
					if err != nil {
						mu.Lock()
						if firstErr == nil {
							firstErr = fmt.Errorf("qwen4: layer %d expert %d %s: %w", l, e, p, err)
						}
						mu.Unlock()
						break
					}
				}
			}
		}()
	}
	for e := 0; e < s.experts; e++ {
		work <- e
	}
	close(work)
	wg.Wait()
	return firstErr
}
