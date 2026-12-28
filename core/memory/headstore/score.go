package headstore

// score.go: the measurement of the memory head (ScoreSeqs): the log-probability the model (alone, or corrected by the head) gives to the tokens of a text, teacher forced
// through the production prefill (PrefillSink) and the production head (memhead.TwoScale.Apply). The normalisation of the rows the head did not touch is host math over the
// downloaded logits; it exists to measure what the head holds (tests, the knowledge sync's checks), the decode path never uses it.

import (
	"context"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// ScoreSeqs returns, for every sequence, the natural-log probability of tokens[i+1] given tokens[:i+1] for i = 0..len-2 (the model alone, or with the head when withHead
// and the store holds live places).
func (s *Store) ScoreSeqs(ctx context.Context, seqs [][]int32, withHead bool) ([][]float64, error) {
	hi := s.mr.HeadInfo()
	d, vocab := hi.Dim, hi.Vocab
	head := s.Head()
	if !withHead {
		head = nil
	}
	out := make([][]float64, len(seqs))
	const batch = 8
	for lo := 0; lo < len(seqs); lo += batch {
		part := seqs[lo:min(lo+batch, len(seqs))]
		runs := make([]atomRun, len(part))
		total := 0
		for i, q := range part {
			if len(q) < 2 {
				return nil, fmt.Errorf("headstore: ScoreSeqs: sequence %d has %d tokens", lo+i, len(q))
			}
			runs[i] = atomRun{toks: q, off: total, rows: len(q) - 1}
			total += len(q) - 1
		}
		buf, err := s.drv.Alloc(int64(total) * int64(d) * 4)
		if err != nil {
			return nil, err
		}
		sink := &batchSink{g: s.drv, buf: buf, d: d, runs: runs, next: make([]int, len(runs))}
		s.mr.ClearPrefixCache()
		prompts := make([][]int32, len(part))
		copy(prompts, part)
		_, err = s.mr.GenerateBatched(ctx, prompts, text.SamplingConfig{Temperature: 0}, 1, nil, nil, &llm.BatchedExtras{ImageTokenID: -1, PrefillSink: sink})
		if err == nil {
			err = s.scoreRows(buf, runs, d, vocab, head, out[lo:lo+len(part)])
		}
		_ = s.drv.Free(buf)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// scoreRows writes the log-probabilities of the next tokens of runs (their hidden rows in buf) to out, chunk by chunk through the LM head and the memory head.
func (s *Store) scoreRows(buf backend.DevicePtr, runs []atomRun, d, vocab int, head backend.MemoryHead, out [][]float64) error {
	const ch = 16
	logits, err := s.drv.Alloc(int64(ch) * int64(vocab) * 4)
	if err != nil {
		return err
	}
	defer func() { _ = s.drv.Free(logits) }()
	host := make([]float32, ch*vocab)
	cap := float64(s.mr.HeadInfo().Softcap)
	for si, r := range runs {
		out[si] = make([]float64, r.rows)
		for c := 0; c < r.rows; c += ch {
			n := min(ch, r.rows-c)
			h := buf.Offset(int64(r.off+c)*int64(d)*4, int64(n)*int64(d)*4)
			if err := s.mr.HeadLogits(s.ctx, h, logits, n); err != nil {
				return err
			}
			var ev []backend.MemHeadEvidence
			if head != nil {
				if err := head.Apply(s.ctx, h, logits, n, vocab); err != nil {
					return err
				}
				if ev, err = s.h.Evidence(s.ctx, n); err != nil {
					return err
				}
			}
			if err := s.drv.CommitDeferred(s.ctx.Stream); err != nil {
				return err
			}
			if err := s.drv.SynchronizeDevice(); err != nil {
				return err
			}
			if err := s.drv.MemcpyD2H(f32bytes(host[:n*vocab]), logits.Offset(0, int64(n)*int64(vocab)*4)); err != nil {
				return err
			}
			for k := 0; k < n; k++ {
				row := host[k*vocab : (k+1)*vocab]
				t := int(r.toks[c+k+1])
				if t < 0 || t >= vocab {
					out[si][c+k] = math.NaN()
					continue
				}
				if ev != nil && ev[k].Weight > 0 { // the row holds log p'
					out[si][c+k] = float64(row[t])
					continue
				}
				mx := math.Inf(-1)
				for i := range row { // the model's own distribution: softcapped logits, log-softmax
					x := float64(row[i])
					if cap > 0 {
						x = cap * math.Tanh(x/cap)
					}
					row[i] = float32(x)
					mx = math.Max(mx, x)
				}
				sum := 0.0
				for _, x := range row {
					sum += math.Exp(float64(x) - mx)
				}
				out[si][c+k] = float64(row[t]) - mx - math.Log(sum)
			}
		}
	}
	return nil
}

// f32bytes views x as its bytes, for the device copy.
func f32bytes(x []float32) []byte {
	return membytes.Of(x)
}
