package tests

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// BenchmarkQwenGeneration measures one greedy 128-token completion of the
// hybrid Qwen checkpoint per iteration and reports prefill and decode
// throughput.
func BenchmarkQwenGeneration(b *testing.B) {
	requireE2E(b)
	mr, err := llm.NewModelRunner(cachedModelPath(b, QWEN_HYBRID_MODEL), llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM})
	require.NoError(b, err)
	defer mr.Close()

	const prompt = "Explain in detail why the sky appears blue during the day and red at sunset."
	opts := llm.CompletionOptions{Config: greedy, MaxTokens: 128, Speculative: []string{"off"}}
	var prefillTok, decodeTok int
	var prefillSec, decodeSec float64
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var s llm.BatchedStats
		_, gerr := completeOne(context.Background(), mr, prompt, opts, &s)
		require.NoError(b, gerr)
		prefillTok += s.PrefillTokens
		decodeTok += s.DecodeTokens
		prefillSec += s.PrefillDur.Seconds()
		decodeSec += s.DecodeDur.Seconds()
	}
	if prefillSec > 0 {
		b.ReportMetric(float64(prefillTok)/prefillSec, "prefill-tok/s")
	}
	if decodeSec > 0 {
		b.ReportMetric(float64(decodeTok)/decodeSec, "decode-tok/s")
	}
}
