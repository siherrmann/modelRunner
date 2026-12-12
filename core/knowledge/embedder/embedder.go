// Package embedder is EmbeddingGemma 2 as a plain text -> vector function (modelrunner/modalities/embed): ONE batched, packed path on every platform. It copies no logic of the
// embed package; it applies the document / query / similarity prefix, cuts the batches and serialises calls (one call at a time reaches the pipeline, so a background Warm and
// the first real batch do not race). The vectors are the pipeline's: unit length, 768 floats.
//
// The miner stores Sig() with its dense index and only queries it with the same signature: "eg2:" + the checkpoint folder name + a hash of the prefixes when they differ from the
// defaults (the default prefixes give exactly the signature "eg2:<folder>" the miner has always written).
package embedder

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/modalities/embed"
)

// runner is the part of *embed.EmbedPipeline the embedder uses (a fake in tests).
type runner interface {
	CreateEmbedding(ctx context.Context, in embed.EmbedInput) (embed.EmbedResult, error)
	Close() error
}

// Embedder embeds texts with EmbeddingGemma 2. Safe for concurrent use.
type Embedder struct {
	r                   runner
	mu                  sync.Mutex
	sig                 string
	dim                 int
	doc, query, similar string
	batch               int
}

func prefixOr(v, def string) string {
	switch v {
	case "":
		return def
	case NoPrefix:
		return ""
	}
	return v
}

// Open prepares EmbeddingGemma 2; the weights are loaded on the first use (or Warm).
func Open(o Options) (*Embedder, error) {
	if o.Dir == "" {
		return nil, fmt.Errorf("embedder: Options.Dir (the EmbeddingGemma 2 folder) is required")
	}
	pl, err := gpuer.ParsePlatform(o.Platform)
	if err != nil {
		return nil, err
	}
	if pl == gpuer.PLATFORM_AUTO {
		pl = gpuer.DetectPlatform()
	}
	return newEmbedder(embed.NewEmbedPipeline(pl, o.Dir), o), nil
}

func newEmbedder(r runner, o Options) *Embedder {
	e := &Embedder{r: r, dim: DefaultDim, batch: o.Batch,
		doc: prefixOr(o.DocPrefix, embed.PrefixDocument), query: prefixOr(o.QueryPrefix, embed.PrefixSearchQuery), similar: prefixOr(o.SimilarPrefix, embed.PrefixSentenceSimilar)}
	if e.batch <= 0 {
		e.batch = DefaultBatch
	}
	e.sig = "eg2:" + filepath.Base(filepath.Clean(o.Dir))
	if e.doc != embed.PrefixDocument || e.query != embed.PrefixSearchQuery || e.similar != embed.PrefixSentenceSimilar {
		h := sha256.Sum256([]byte(e.doc + "\x00" + e.query + "\x00" + e.similar))
		e.sig += "|p" + hex.EncodeToString(h[:4])
	}
	return e
}

// Sig identifies everything that changes the vectors (model folder, prefixes).
func (e *Embedder) Sig() string { return e.sig }

// Dim is the length of every vector (DefaultDim until the first text has been embedded, then the length the pipeline returned).
func (e *Embedder) Dim() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.dim
}

func (e *Embedder) run(ctx context.Context, prefix string, texts []string) ([][]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([][]float32, 0, len(texts))
	for s := 0; s < len(texts); s += e.batch {
		end := min(s+e.batch, len(texts))
		items := make([]embed.EmbedItem, end-s)
		for i, t := range texts[s:end] {
			items[i] = embed.EmbedItem{Text: prefix + t}
		}
		er, err := e.r.CreateEmbedding(ctx, embed.EmbedInput{Items: items})
		if err != nil {
			return nil, err
		}
		if len(er.Embeddings) != len(items) {
			return nil, fmt.Errorf("embedder: the pipeline returned %d vectors for %d texts", len(er.Embeddings), len(items))
		}
		e.dim = er.Dim
		out = append(out, er.Embeddings...)
	}
	return out, nil
}

// Docs embeds document texts (atoms of an index) with the document prefix.
func (e *Embedder) Docs(ctx context.Context, texts []string) ([][]float32, error) {
	return e.run(ctx, e.doc, texts)
}

// Queries embeds question texts with the query prefix.
func (e *Embedder) Queries(ctx context.Context, texts []string) ([][]float32, error) {
	return e.run(ctx, e.query, texts)
}

// Similar embeds short texts (names) with the sentence-similarity prefix.
func (e *Embedder) Similar(ctx context.Context, texts []string) ([][]float32, error) {
	return e.run(ctx, e.similar, texts)
}

// Warm loads the weights and compiles the first program shape, so the first real batch finds the model ready. Safe to call in the background.
func (e *Embedder) Warm(ctx context.Context) error {
	_, err := e.Docs(ctx, []string{"warm-up"})
	return err
}

// Close releases the model and the device.
func (e *Embedder) Close() error { return e.r.Close() }

// Loaded reports that the weights are in VRAM already (false before the first call or Warm).
func (e *Embedder) Loaded() bool {
	l, ok := e.r.(interface{ Loaded() bool })
	return ok && l.Loaded()
}
