package tests

import (
	"context"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// hiddenSink is a backend.PrefillSink that copies the head input of every prefill tile to the host.
type hiddenSink struct {
	d   backend.GPUDriver
	out []float32
}

// Prefill copies the rows*d head inputs of one tile.
func (s *hiddenSink) Prefill(ctx backend.DriverContext, h backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error {
	buf := make([]float32, rows*d)
	if err := s.d.SynchronizeDevice(); err != nil {
		return err
	}
	if err := s.d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&buf[0])), len(buf)*4), h); err != nil {
		return err
	}
	s.out = append(s.out, buf...)
	return nil
}

// prefillHidden loads the checkpoint at path under limitMB (0: resident) and returns the head inputs of a prefill of
// prompt, and whether the load streamed layers.
func prefillHidden(t *testing.T, path string, limitMB int, prompt string) ([]float32, bool) {
	t.Helper()
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, GPULimitMB: limitMB})
	require.NoError(t, err)
	defer mr.Close()
	toks, err := mr.Tokenizer.Encode(prompt, true, false)
	require.NoError(t, err)
	s := &hiddenSink{d: mr.Gpuer.Driver}
	_, err = mr.GenerateBatched(context.Background(), [][]int32{toks}, greedyOracleConfig, 1, nil, nil, &llm.BatchedExtras{PrefillSink: s})
	require.NoError(t, err)
	return s.out, mr.ResidencePlan().NumResident < len(mr.Layouts())
}

// TestStreamedMatchesResident checks that a model whose layers stream through --gpu-limit-mb computes exactly what the
// resident model computes: the layer programs of a streamed model are the resident program cut at layer boundaries,
// so any difference is a step the streamed path leaves out or binds to the wrong weights.
func TestStreamedMatchesResident(t *testing.T) {
	requireE2E(t)
	cases := []struct {
		name, file string
		limitMB    int
	}{
		{"Gemma 4 E4B", "gemma-4-E4B-it-Q4_K_M.gguf", 1024},
		{"olmOCR 2", "olmocr-2-7b-1025-Q4_K_M.gguf", 2500},
		{"Inkling 2 with its depth-mix tail", "Inkling-2-Mini-Q4_0.gguf", 400},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			path := cachedModelPath(t, c.file)
			const prompt = "Describe how photosynthesis works in plants and why it matters."
			resident, streamedRes := prefillHidden(t, path, 0, prompt)
			require.False(t, streamedRes, "the reference load keeps every layer on the device")
			streamed, streaming := prefillHidden(t, path, c.limitMB, prompt)
			require.True(t, streaming, "the limit makes the model stream")
			assert.Equal(t, resident, streamed)
		})
	}
}
