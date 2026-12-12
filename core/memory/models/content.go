package models

import (
	"time"
)

// Document is one unit of the global corpus.
type Document struct {
	ID      string
	Version uint32
	Text    string
	Meta    map[string]string
}

// WeaveFunc turns a document into blocks (chunking + prefill happen inside; it
// is called from Workers goroutines in parallel).
type WeaveFunc func(Document) ([]*Block, error)

// IngestStats reports a bulk ingest.
type IngestStats struct {
	Docs, Blocks, NewBlocks int
	Tokens                  int64
	Elapsed                 time.Duration
	TokensPerSec            float64
}
