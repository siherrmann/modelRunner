package extract

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/stretchr/testify/require"
)

// spreadTexts are the texts of the word-spread tests: the 250 atoms of the W26 parity set plus up to 1200 paragraphs of the docs corpus of the retrieval evaluation (when it
// is present), so that the word counts range from a few words to several hundred and a batch with a spread has many different ones.
func spreadTexts(t *testing.T) []string {
	t.Helper()
	var atoms []struct {
		Text string `json:"text"`
	}
	loadJSON(t, "../../../../baseline/W26_atoms250.json", &atoms)
	var texts []string
	for _, a := range atoms {
		texts = append(texts, a.Text)
	}
	// (a paragraph of thousands of tokens is beyond the attention kernel of the encoder; atoms of the index are far shorter)
	root := "../../../.cache/s5/corpus/docs"
	n := 0
	_ = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(p, ".md") || n >= 1200 {
			return nil
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return nil
		}
		for _, para := range strings.Split(string(b), "\n\n") {
			if w := len(strings.Fields(para)); w >= 3 && len(para) < 3000 && n < 1200 {
				texts = append(texts, strings.TrimSpace(para))
				n++
			}
		}
		return nil
	})
	return texts
}

// TestGlinerWordSpreadBitIdentical: batches whose sequences differ in word count (BatchOptions.WordSpread, the default) give exactly the entities, scores (bit for bit) and words
// of one-word-count batches (negative spread) for gliner-x-base, the model of the index: the score GEMM keeps the row count of its own sequence and every other op is row independent.
// (gliner-small-v2.1 is not batch invariant even with one word count per batch -- scores move by up to 1e-3 when the token budget changes -- so it is not tested bit for bit.)
func TestGlinerWordSpreadBitIdentical(t *testing.T) {
	texts := spreadTexts(t)
	labels := []string{"person", "organization", "location", "date", "law or legal norm", "legal concept", "software or technology", "concept or term", "document"}
	for _, plat := range goldPlatforms(t) {
		for _, model := range []string{"gliner-x-base"} {
			t.Run(plat.String()+"/"+model, func(t *testing.T) {
				dir := grapherModel(t, model)
				texts := texts
				if plat == gpuer.PLATFORM_CPU {
					texts = texts[:150] // the CPU platform runs the same code, slowly
				}
				p := NewExtractPipeline(plat, dir)
				defer p.Close()
				ctx := context.Background()
				one, err := p.CreateExtraction(ctx, ExtractInput{Texts: texts, Labels: labels, Threshold: 0.3, Batch: BatchOptions{WordSpread: -1}})
				require.NoError(t, err)
				for _, opt := range []BatchOptions{{}, {WordSpread: 0.5, TokenBudget: 16384}} {
					many, err := p.CreateExtraction(ctx, ExtractInput{Texts: texts, Labels: labels, Threshold: 0.3, Batch: opt})
					require.NoError(t, err)
					require.Len(t, many, len(one))
					ents := 0
					for i := range one {
						require.Equalf(t, one[i].Words, many[i].Words, "text %d words", i)
						require.Lenf(t, many[i].Entities, len(one[i].Entities), "text %d: entity count (spread %v)", i, opt.WordSpread)
						for k, e := range one[i].Entities {
							g := many[i].Entities[k]
							require.Equalf(t, e.Start, g.Start, "text %d entity %d", i, k)
							require.Equalf(t, e.End, g.End, "text %d entity %d", i, k)
							require.Equalf(t, e.Label, g.Label, "text %d entity %d", i, k)
							require.Equalf(t, math.Float32bits(e.Score), math.Float32bits(g.Score), "text %d entity %d: score %v vs %v", i, k, e.Score, g.Score)
							ents++
						}
					}
					t.Logf("%d texts, %d entities identical (spread %v, token budget %d)", len(texts), ents, opt.WordSpread, opt.TokenBudget)
				}
			})
		}
	}
}
