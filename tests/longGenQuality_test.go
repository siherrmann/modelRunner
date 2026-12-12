package tests

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// longGenRunner loads the checkpoint name of the .cache folder.
func longGenRunner(t *testing.T, name string) *llm.ModelRunner {
	t.Helper()
	modelPath := cachedModelPath(t, name)
	mr, err := llm.NewModelRunner(modelPath, llm.RunnerOptions{
		Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM,
	})
	require.NoError(t, err)
	return mr
}

func genWith(t *testing.T, mr *llm.ModelRunner, prompt string, n int, spec []string) string {
	t.Helper()
	start := time.Now()
	out, err := completeOne(context.Background(), mr, prompt, llm.CompletionOptions{Config: greedy, MaxTokens: n, Speculative: spec}, nil)
	require.NoError(t, err)
	t.Logf("  n=%-4d spec=%-9v %6s -> %d chars", n, spec, time.Since(start).Round(time.Millisecond), len(out))
	return out
}

// TODO: add comment
func commonPrefix(a, b string) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

func TestLongGenerationMatchesSpeculativeOff(t *testing.T) {
	requireE2E(t)
	for _, m := range []struct{ name, file string }{
		{"gemma", GEMMA_MODEL},
		{"qwen", QWEN_HYBRID_MODEL},
	} {
		t.Run(m.name, func(t *testing.T) {
			mr := longGenRunner(t, m.file)
			defer mr.Close()

			const prompt = "List the planets of the solar system in order from the sun, with one sentence about each."
			const n = 256

			auto := genWith(t, mr, prompt, n, nil)
			off := genWith(t, mr, prompt, n, []string{"off"})

			p := commonPrefix(auto, off)
			assert.Equalf(t, off, auto, "speculative(auto) != speculative(off) at temperature 0\n"+
				"  diverges after %d chars\n  auto: %q\n  off:  %q", p, tail(auto, p), tail(off, p))

			short := genWith(t, mr, prompt, n/3, []string{"off"})
			k := min(len(off), len(short))
			p = commonPrefix(off, short)
			assert.Equalf(t, off[:k], short[:k], "long generation is not a continuation of the short one\n"+
				"  diverges after %d chars\n  long:  %q\n  short: %q", p, tail(off, p), tail(short, p))
		})
	}
}

func tail(s string, from int) string {
	if from > len(s) {
		from = len(s)
	}
	s = s[from:]
	if len(s) > 90 {
		s = s[:90]
	}
	return s
}
