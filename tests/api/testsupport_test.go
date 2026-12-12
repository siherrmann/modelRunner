// Package api_test runs every model kind of the API on the real checkpoints of
// the repository's .cache folder: one test per Create<Result> method, one
// subtest per cached checkpoint of that kind. A subtest whose checkpoint is not
// in .cache skips; nothing runs without CODER_E2E=1.
//
//	CODER_E2E=1 go test -p 1 -count=1 -timeout 1800s ./tests/api/...
package api_test

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/model"
)

const (
	// CACHE_DIR is the repository's .cache folder, seen from this package.
	CACHE_DIR = "../../.cache"
	// SPEECH_SNIPPET is the speech recording the repository carries as a
	// test fixture.
	SPEECH_SNIPPET = "../../core/media/audio/testdata/speech_snippet.mp3"
)

// requireE2E skips the calling test unless CODER_E2E=1: every test here loads
// real checkpoints on the real backend.
func requireE2E(t *testing.T) {
	t.Helper()
	if os.Getenv("CODER_E2E") != "1" {
		t.Skip("real checkpoints on the real backend: set CODER_E2E=1")
	}
}

// cached returns the absolute path of name in .cache and skips the calling
// test when it is missing. A file must be larger than 1 KiB, so a placeholder
// left by an interrupted download does not count; a folder must exist.
func cached(t *testing.T, name string) string {
	t.Helper()
	p, err := filepath.Abs(filepath.Join(CACHE_DIR, name))
	require.NoError(t, err)
	st, err := os.Stat(p)
	if err != nil || (!st.IsDir() && st.Size() <= 1<<10) {
		t.Skipf("%s not in .cache or a placeholder", name)
	}
	return p
}

// open opens a ModelRunner that the end of the test closes.
func open(t *testing.T) *modelrunner.ModelRunner {
	t.Helper()
	ctx := context.Background()
	mr, err := modelrunner.Open(ctx, modelrunner.Options{})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, mr.Close(ctx)) })
	return mr
}

// load opens a ModelRunner and creates the model m on it.
func load(t *testing.T, m *model.Model) (*modelrunner.ModelRunner, *model.Model) {
	t.Helper()
	mr := open(t)
	got, err := mr.CreateModel(context.Background(), m)
	require.NoError(t, err)
	return mr, got
}

// greedy decodes greedily, so answers are reproducible.
var greedy = &model.Sampling{Temperature: 0, TopK: 1, TopP: 1, RepetitionPenalty: 1}

// cosine is the cosine similarity of two vectors of the same length.
func cosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / math.Sqrt(na*nb)
}
