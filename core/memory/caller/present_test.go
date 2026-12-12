package caller

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestBestWindowKeepsTheTailOfTheFact(t *testing.T) {
	toks := make([]int32, 384)
	for i := range toks {
		toks[i] = int32(1000 + i)
	}
	q := map[int32]float64{}
	for i := 200; i < 212; i++ { // the question's words sit in tokens 200..211; the answer (the number) follows them
		q[toks[i]] = 3
	}
	s, best := BestWindow(toks, q, 80)
	require.Greater(t, best, 0.0)
	require.LessOrEqual(t, s, 200, "all question words inside")
	require.GreaterOrEqual(t, s+80, 211+25, "at least 25 tokens after the last matched word")
}
