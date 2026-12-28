// Package tokenrows is the model side of the token-embedding recall: it reads texts into the contextual rows of one layer, on the host, for an application to hand
// to the miner. The selection over those rows (the cloud, its index and the selection of a question) lives in the miner (github.com/siherrmann/miner, core/recall);
// this package only reads rows.
package tokenrows

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// Reader reads texts into rows with a loaded decoding model. Plain data out: []int32 and []float32.
//
//	sig := r.Signature()                      the identity of the rows (model file, tap layer): the cache key of the store
//	rows, _ := r.Rows(texts)                  what the model reads out of each text (token ids + rows), for the store
//	q, _ := r.QuestionRows(question)          the rows of a question (or of the background text), for the selection
type Reader struct {
	mr  *llm.ModelRunner
	opt ReaderOptions
	sig string
}

// ReaderOptions of a Reader; zero values take the defaults.
type ReaderOptions struct {
	// Layer is the tap layer of the rows (default 14).
	Layer int
	// MaxTokens cuts every text at its end (default 1500); QuestionTokens the question (default 768), which keeps its end: a question that
	// carries the conversation before it ends with what is asked now.
	MaxTokens, QuestionTokens int
	// Batch is the number of texts read per prefill call (default DefaultRowBatch).
	Batch int
}

// TextRows is what the model read out of one text.
type TextRows struct {
	Tokens []int32   // token id of every row (the text without its first token)
	Rows   []float32 // len(Tokens) rows of D floats
}

// NewReader wraps a loaded decoding model. modelPath is the model file the runner was loaded from: with the layer it names the signature of the rows.
func NewReader(mr *llm.ModelRunner, modelPath string, o ReaderOptions) (*Reader, error) {
	if o.Layer <= 0 {
		o.Layer = 14
	}
	if o.MaxTokens <= 0 {
		o.MaxTokens = 1500
	}
	if o.QuestionTokens <= 0 {
		o.QuestionTokens = 768
	}
	if o.Batch <= 0 {
		o.Batch = DefaultRowBatch
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		return nil, fmt.Errorf("tokenrows: model file: %w", err)
	}
	// rowsVersion names the computation: v2 is the first where a model that still streams layers (right after it is loaded) stops at the tap layer too; rows of v1
	// read in that phase were the hidden state after the last layer, mixed with the tapped ones.
	const rowsVersion = 2
	sig := fmt.Sprintf("gguf=%s|bytes=%d|tap=%d|max=%d|v=%d|rows=normed hidden state after the tap layer, positions 1..n-1", filepath.Base(modelPath), st.Size(), o.Layer, o.MaxTokens, rowsVersion)
	return &Reader{mr: mr, opt: o, sig: sig}, nil
}

// Signature is the identity of the rows this reader produces and reads.
func (r *Reader) Signature() string { return r.sig }

// encode reads every text as token ids, at most maxTok of them: the first ones, or with keepEnd the first token (the start of the sequence) and
// the last maxTok-1.
func (r *Reader) encode(texts []string, maxTok int, keepEnd bool) ([][]int32, error) {
	seqs := make([][]int32, len(texts))
	for i, t := range texts {
		ids, err := r.mr.Tokenizer.Encode(t, true, true)
		if err != nil {
			return nil, err
		}
		if keepEnd && len(ids) > maxTok && maxTok > 1 {
			ids = append(ids[:1:1], ids[len(ids)-(maxTok-1):]...)
		}
		s := make([]int32, min(len(ids), maxTok))
		for j := range s {
			s[j] = int32(ids[j])
		}
		if len(s) < 2 {
			return nil, fmt.Errorf("tokenrows: text %d reads as %d tokens, needs 2", i, len(s))
		}
		seqs[i] = s
	}
	return seqs, nil
}

// Rows reads every text (its own context, cut at MaxTokens) and returns what the model read out of it, on the host.
func (r *Reader) Rows(texts []string) ([]TextRows, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	seqs, err := r.encode(texts, r.opt.MaxTokens, false)
	if err != nil {
		return nil, err
	}
	return r.hostRows(seqs, r.opt.Batch)
}

// QuestionRows reads one question (or the background text of the selection) cut at QuestionTokens, keeping its end, and returns what the model read out of it, on
// the host.
func (r *Reader) QuestionRows(text string) (TextRows, error) {
	seqs, err := r.encode([]string{text}, r.opt.QuestionTokens, true)
	if err != nil {
		return TextRows{}, err
	}
	out, err := r.hostRows(seqs, 1)
	if err != nil {
		return TextRows{}, err
	}
	return out[0], nil
}

// hostRows reads the token sequences (at least 2 tokens each) batch at a time and copies their rows to the host, one TextRows per sequence.
func (r *Reader) hostRows(seqs [][]int32, batch int) ([]TextRows, error) {
	rows, err := ModelRows(r.mr, seqs, r.opt.Layer, batch)
	if err != nil {
		return nil, err
	}
	defer func() { _ = r.mr.Gpuer.Driver.Free(rows.X) }()
	host := make([]float32, len(rows.Tokens)*rows.D)
	if err := r.mr.Gpuer.Driver.MemcpyD2H(membytes.Of(host), rows.X); err != nil {
		return nil, err
	}
	out := make([]TextRows, len(seqs))
	for i := range out {
		a, b := rows.Offs[i], rows.Offs[i+1]
		out[i] = TextRows{Tokens: rows.Tokens[a:b], Rows: host[a*rows.D : b*rows.D]}
	}
	return out, nil
}
