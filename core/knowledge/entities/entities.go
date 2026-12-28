// Package entities is knowledgator/gliner-x-base as a plain texts -> entity spans function (modelrunner/modalities/extract; every operation is a platform operation: cpu, rocm,
// cuda, metal). The model reports word indexes; this package turns them into byte offsets into the text it was given and drops spans that do not map to a non-empty range.
//
// Sig() identifies everything that changes the answers (model folder, threshold, labels) and is the cache key the miner keeps next to every atom's entities.
package entities

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/modalities/extract"
)

// BatchOptions is the packed batching of the extract pipeline (zero value: its defaults).
type BatchOptions = extract.BatchOptions

// Model is a loaded gliner-x-base. Safe for concurrent use (one call at a time reaches the device).
type Model struct {
	p         extractor
	labels    []string
	threshold float32
	sig       string
	dir       string
	batch     BatchOptions
	mu        sync.Mutex
	once      sync.Once
	loadErr   error
	// LoadDur is the time the first use spent loading the weights and warming up.
	LoadDur time.Duration
}

// extractor is the part of *extract.ExtractPipeline the model uses (a fake in tests).
type extractor interface {
	CreateExtraction(ctx context.Context, in extract.ExtractInput) ([]extract.ExtractResult, error)
	Close() error
}

// Open prepares the model; the weights are loaded on first use, so a run that has nothing to read never touches the model or the device.
func Open(o Options) (*Model, error) {
	if o.Dir == "" {
		return nil, fmt.Errorf("entities: Options.Dir (the gliner-x-base folder) is required")
	}
	pl, err := gpuer.ParsePlatform(o.Platform)
	if err != nil {
		return nil, err
	}
	if pl == gpuer.PLATFORM_AUTO {
		pl = gpuer.DetectPlatform()
	}
	return newModel(extract.NewExtractPipeline(pl, o.Dir), o), nil
}

func newModel(p extractor, o Options) *Model {
	labels, threshold := o.Labels, o.Threshold
	if labels == nil {
		labels = DefaultLabels
	}
	if threshold == 0 {
		threshold = DefaultThreshold
	}
	h := sha256.Sum256([]byte(strings.Join(labels, "\x00")))
	return &Model{p: p, labels: labels, threshold: threshold, dir: o.Dir, batch: o.Batch,
		sig: fmt.Sprintf("gliner:%s|t%.2f|%s", filepath.Base(filepath.Clean(o.Dir)), threshold, hex.EncodeToString(h[:4]))}
}

func (m *Model) load() error {
	m.once.Do(func() {
		t := time.Now()
		_, m.loadErr = m.extract(context.Background(), []string{"Warm-up text for the Bürgerliches Gesetzbuch in Berlin."})
		m.LoadDur = time.Since(t)
	})
	return m.loadErr
}

// Sig identifies model, threshold and labels.
func (m *Model) Sig() string { return m.sig }

// Close releases the model and the device.
func (m *Model) Close() error { return m.p.Close() }

// Extract returns, for every text, its spans (byte offsets into the text); the result is index-aligned with texts.
func (m *Model) Extract(ctx context.Context, texts []string) ([][]Span, error) {
	if err := m.load(); err != nil {
		return nil, fmt.Errorf("entities: load %s: %w", m.dir, err)
	}
	return m.extract(ctx, texts)
}

func (m *Model) extract(ctx context.Context, texts []string) ([][]Span, error) {
	m.mu.Lock()
	res, err := m.p.CreateExtraction(ctx, extract.ExtractInput{Texts: texts, Labels: m.labels, Threshold: m.threshold, Batch: m.batch})
	m.mu.Unlock()
	if err != nil {
		return nil, err
	}
	if len(res) != len(texts) {
		return nil, fmt.Errorf("entities: the pipeline returned %d results for %d texts", len(res), len(texts))
	}
	out := make([][]Span, len(texts))
	for i, r := range res {
		if len(r.Entities) == 0 {
			continue
		}
		spans, err := spansOf(texts[i], r.Entities) // #nosec G602 -- res and texts have the same length, checked above
		if err != nil {
			return nil, fmt.Errorf("entities: text %d: %w", i, err)
		}
		out[i] = spans
	}
	return out, nil
}

// spansOf converts word-index spans of the model to byte offsets into text. Offsets of the model are code point offsets of words.
func spansOf(text string, es []extract.EntitySpan) ([]Span, error) {
	_, offs := extract.WordOffsets(text)
	byteAt := runeToByte(text)
	var out []Span
	for _, e := range es {
		if e.Start < 0 || e.End >= len(offs) || e.Start > e.End {
			return nil, fmt.Errorf("entity words [%d,%d] outside the %d words", e.Start, e.End, len(offs))
		}
		s, en := offs[e.Start][0], offs[e.End][1]
		if s < 0 || en >= len(byteAt) || s >= en {
			continue
		}
		out = append(out, Span{Start: byteAt[s], End: byteAt[en], Label: e.Label, Score: e.Score})
	}
	return out, nil
}

// runeToByte maps a code point index to the byte offset of that code point; the entry past the last code point is len(text).
func runeToByte(s string) []int {
	t := make([]int, 0, utf8.RuneCountInString(s)+1)
	for i := range s {
		t = append(t, i)
	}
	return append(t, len(s))
}
