package store

import (
	"math"
	"math/rand"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// blockTok is the block size the tests use.
const blockTok = 16

// testCfg is the Manager configuration of the tests: store/2 with the test tokenizer fingerprint.
func testCfg() Config { return Config{Tokenizer: "test", Dim: 64} }

// mkBlock builds a block of n tokens tok, tok+1, ...; topic only documents which topic the caller means (blocks of one topic share a token range
// when the caller derives tok from it). r is accepted for call-site compatibility with the former K/V helpers and ignored.
func mkBlock(r *rand.Rand, topic, n int, tok int32) *models.Block {
	_ = r
	b := &models.Block{Tokens: make([]int32, n)}
	for i := range b.Tokens {
		b.Tokens[i] = tok + int32(i)
	}
	if n > 1 {
		b.Tokens[n-1] = markerOf(topic) // every block of a topic carries the topic marker: a lexical query for the marker finds the topic
	}
	return b
}

// markerOf is the token that marks the blocks of a topic.
func markerOf(topic int) int32 { return 800000 + int32(topic) }

// retrieveT is the lexical stand-in of the former vector retrieval in the tests: the blocks of every readable scope that carry the topic marker.
func retrieveT(c *Context, topic, k int) ([]models.Result, error) {
	var out []models.Result
	for _, hs := range c.LexSearchAll([]int32{markerOf(topic)}, k) {
		for _, h := range hs.Hits {
			out = append(out, models.Result{Ref: h.Ref, Kind: hs.Kind, Principal: hs.Principal, Level: hs.Level, Score: float32(h.Score)})
		}
	}
	return out, nil
}

func approx(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

// crash closes every scope of the manager WITHOUT sealing: what a killed process leaves behind (runs of earlier seals + the WAL).
func crash(m *Manager) { m.Abandon() }

// Documents and Into are the serial test stand-ins of filler.Documents / filler.Into (bulk ingest moved to memory/filler in W5.1; an in-package test of store
// cannot import it: import cycle). Same effect on the store: each document replaces its older versions, the IngestHook sees the stored refs.
func Documents(sc *Scope, docs []models.Document, weave models.WeaveFunc, workers int) (models.IngestStats, error) {
	return documentsBy(sc, 0, docs, weave)
}

func Into(c *Context, target string, docs []models.Document, weave models.WeaveFunc, workers int) (models.IngestStats, error) {
	sc, err := c.WriteScope(target)
	if err != nil {
		return models.IngestStats{}, err
	}
	return documentsBy(sc, c.Writer(target), docs, weave)
}

func documentsBy(sc *Scope, member uint32, docs []models.Document, weave models.WeaveFunc) (models.IngestStats, error) {
	var st models.IngestStats
	for _, d := range docs {
		bl, err := weave(d)
		if err != nil {
			return st, err
		}
		added, _, refs, err := sc.ReplaceSourceRefsBy(member, d.ID, d.Version, bl)
		if err != nil {
			return st, err
		}
		if sc.IngestHook != nil {
			sc.IngestHook(d, refs, bl)
		}
		st.Docs++
		st.Blocks += len(bl)
		st.NewBlocks += added
	}
	return st, nil
}
