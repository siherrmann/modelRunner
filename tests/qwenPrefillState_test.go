package tests

import (
	"context"
	"fmt"
	"hash/fnv"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// hashSink is a PrefillSink that hashes the (normed) head input rows of every prefill tile it receives. It reads the rows back
// to the host for the hash only (test instrumentation, not part of the inference path).
type hashSink struct {
	drv backend.GPUDriver
	h   interface {
		Write([]byte) (int, error)
		Sum64() uint64
	}
}

func (s *hashSink) Prefill(ctx backend.DriverContext, h backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error {
	if err := s.drv.SynchronizeDevice(); err != nil {
		return err
	}
	buf := make([]float32, rows*d)
	if err := s.drv.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&buf[0])), len(buf)*4), h.Offset(0, int64(len(buf))*4)); err != nil {
		return err
	}
	_, err := s.h.Write(unsafe.Slice((*byte)(unsafe.Pointer(&buf[0])), len(buf)*4))
	return err
}

// prefillStateHash prefills toks with only `layers` layers (0 = all; BatchedExtras.TapLayers) and returns the fnv hash of the
// state the prefill tap delivers.
func prefillStateHash(t *testing.T, mr *llm.ModelRunner, toks []int32, layers int) string {
	t.Helper()
	sink := &hashSink{drv: mr.Gpuer.Driver, h: fnv.New64a()}
	mr.ClearPrefixCache()
	_, err := mr.GenerateBatched(context.Background(), [][]int32{toks}, text.SamplingConfig{}, 1, nil, nil,
		&llm.BatchedExtras{ImageTokenID: -1, PrefillSink: sink, TapLayers: layers})
	require.NoError(t, err)
	return fmt.Sprintf("%016x", sink.h.Sum64())
}

func distinct(hs []string) int {
	seen := map[string]bool{}
	for _, h := range hs {
		seen[h] = true
	}
	return len(seen)
}

// TestQwenPrefillNondeterminismByDepth prefills one prompt repeatedly with 1..4 layers (and all layers) and checks that the state
// the prefill tap delivers is bit-identical across repeats (bisects the layer where non-determinism enters, if any).
// Needs QWEN_HYBRID_MODEL (a Qwen3.5 hybrid GGUF) in .cache.
func TestQwenPrefillNondeterminismByDepth(t *testing.T) {
	requireE2E(t)
	modelPath := cachedModelPath(t, QWEN_HYBRID_MODEL)

	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{
		Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM,
	})
	require.NoError(t, err)
	defer mr.Close()

	toks, err := mr.Tokenizer.Encode("The capital city of France is called", true, false)
	require.NoError(t, err)
	t.Logf("probe prompt: %d tokens", len(toks))
	kinds := ""
	for i := 0; i < 8; i++ {
		if _, isLinear := mr.Reader.Tensors()[fmt.Sprintf("blk.%d.ssm_conv1d.weight", i)]; isLinear {
			kinds += fmt.Sprintf(" %d:delta", i)
		} else {
			kinds += fmt.Sprintf(" %d:FULL", i)
		}
	}
	t.Logf("layer kinds:%s", kinds)

	const repeats = 10
	depths := []int{1, 2, 3, 4, 0}
	for _, d := range depths {
		hs := make([]string, 0, repeats)
		for i := 0; i < repeats; i++ {
			hs = append(hs, prefillStateHash(t, mr, toks, d))
		}
		n := distinct(hs)
		label := fmt.Sprintf("%d", d)
		if d == 0 {
			label = "all"
		}
		t.Logf("layers=%-3s %d/%d distinct hashes  %v", label, n, repeats, hs[:min(3, len(hs))])
		require.Equal(t, 1, n, "prefill state is non-deterministic at depth %s", label)
	}
}
