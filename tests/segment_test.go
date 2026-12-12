package tests

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/modalities/segment"
)

// requireSATCheckpoint returns the SaT checkpoint folder of the .cache folder
// and skips the calling test when its weights are missing.
func requireSATCheckpoint(t *testing.T) string {
	t.Helper()
	dir := filepath.Join("..", ".cache", "grapher-models", "sat-3l-sm")
	cachedModelPath(t, filepath.Join("grapher-models", "sat-3l-sm", "model.safetensors"))
	return dir
}

func loadTestSegment(t *testing.T, dir string) *segment.LoadedSegment {
	t.Helper()
	g, err := gpuer.New(gpuer.PLATFORM_AUTO)
	require.NoError(t, err)
	t.Cleanup(func() { _ = g.Close() })

	ctx := backend.DriverContext{Driver: g.Driver}
	s, err := segment.LoadSegment(ctx, g.Engine, dir)
	require.NoError(t, err)
	t.Cleanup(s.Close)
	return s
}

// TestBoundaryProbs_MatchesRealSaT checks a short text against wtpsplit's own probabilities, written to
// core/modalities/segment/testdata/sat_short_reference.json by gen_sat_reference.py in that folder.
func TestBoundaryProbs_MatchesRealSaT(t *testing.T) {
	requireE2E(t)
	dir := requireSATCheckpoint(t)
	s := loadTestSegment(t, dir)

	raw, err := os.ReadFile(filepath.Join("..", "core", "modalities", "segment", "testdata", "sat_short_reference.json"))
	require.NoError(t, err)
	var ref struct {
		Text  string    `json:"text"`
		Probs []float32 `json:"probs"`
	}
	require.NoError(t, json.Unmarshal(raw, &ref))

	text := "Punta Cana is a resort town in the Dominican Republic. It is known for its beaches. Many tourists visit every year."
	require.Equal(t, text, ref.Text)
	words, probs, err := s.BoundaryProbs(text)
	require.NoError(t, err)

	wantWords := []string{
		"Punta", "Cana", "is", "a", "resort", "town", "in", "the", "Dominican",
		"Republic.", "It", "is", "known", "for", "its", "beaches.", "Many",
		"tourists", "visit", "every", "year.",
	}
	want := ref.Probs
	require.Len(t, words, len(wantWords))
	require.Len(t, probs, len(want))

	for i, w := range words {
		assert.Equalf(t, wantWords[i], w.Text, "word %d", i)
		assert.InDeltaf(t, want[i], probs[i], 0.0005, "word %d (%q)", i, w.Text)
	}

	for _, i := range []int{9, 15, 20} {
		assert.Greaterf(t, probs[i], float32(0.01), "word %d (%q) should score as a boundary", i, words[i].Text)
	}
}

// TestBoundaryProbs_LongTextMatchesRealSaT checks a text longer than one forward pass against wtpsplit, which cuts
// it into its own overlapping windows (core/modalities/segment/testdata/gen_sat_reference.py).
func TestBoundaryProbs_LongTextMatchesRealSaT(t *testing.T) {
	requireE2E(t)
	dir := requireSATCheckpoint(t)
	s := loadTestSegment(t, dir)

	raw, err := os.ReadFile(filepath.Join("..", "core", "modalities", "segment", "testdata", "sat_long_reference.json"))
	require.NoError(t, err)
	var ref struct {
		Text   string    `json:"text"`
		Tokens int       `json:"tokens"`
		Words  []string  `json:"words"`
		Logits []float64 `json:"logits"`
		Probs  []float32 `json:"probs"`
	}
	require.NoError(t, json.Unmarshal(raw, &ref))
	require.Greater(t, ref.Tokens, 510, "the reference text needs more than one window")

	t.Run("every word's probability is wtpsplit's across the windows", func(t *testing.T) {
		words, probs, err := s.BoundaryProbs(ref.Text)
		require.NoError(t, err)
		require.Len(t, words, len(ref.Words))
		for i, w := range words {
			assert.Equalf(t, ref.Words[i], w.Text, "word %d", i)
			assert.InDeltaf(t, ref.Probs[i], probs[i], 0.0005, "word %d (%q)", i, w.Text)
			// wtpsplit sums up to four windows' logits of magnitude up to 14 in float16, whose spacing there is
			// 1/32, so its averages carry about 0.05 of rounding; a different window layout moves logits by up to 2.
			p := float64(probs[i])
			assert.InDeltaf(t, ref.Logits[i], math.Log(p/(1-p)), 0.1, "word %d (%q) logit", i, w.Text)
		}
	})
}

// TODO: add comment
func TestSplit_MatchesRealSaT(t *testing.T) {
	requireE2E(t)
	dir := requireSATCheckpoint(t)
	s := loadTestSegment(t, dir)

	tests := []struct {
		name string
		text string
		want []string
	}{
		{
			name: "straightforward",
			text: "Punta Cana is a resort town in the Dominican Republic. It is known for its beaches. Many tourists visit every year.",
			want: []string{
				"Punta Cana is a resort town in the Dominican Republic. ",
				"It is known for its beaches. ",
				"Many tourists visit every year.",
			},
		},
		{
			name: "abbreviations",
			text: "Dr. Smith went to Washington D.C. yesterday. He met with the president. The meeting lasted 3 hours.",
			want: []string{
				"Dr. Smith went to Washington D.C. yesterday. ",
				"He met with the president. ",
				"The meeting lasted 3 hours.",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sentences, err := s.Split(tt.text, segment.DEFAULT_THRESHOLD)
			require.NoError(t, err)
			require.Len(t, sentences, len(tt.want))
			for i, want := range tt.want {
				assert.Equal(t, want, sentences[i].Text)
			}
		})
	}
}

func TestSplit_EmptyText(t *testing.T) {
	requireE2E(t)
	dir := requireSATCheckpoint(t)
	s := loadTestSegment(t, dir)

	sentences, err := s.Split("", segment.DEFAULT_THRESHOLD)
	require.NoError(t, err)
	assert.Empty(t, sentences)
}
