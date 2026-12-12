package tokenrows

import (
	"context"
	"fmt"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// Rows are the contextual rows of a model layer for a list of token sequences, on the device.
//
//	X       [N x D] f32 the normed hidden state after the tap layer, every sequence without its first token (BOS)
//	Tokens  [N] token id of every row
//	Offs    sequence boundaries: sequence i owns rows [Offs[i], Offs[i+1])
type Rows struct {
	X      backend.DevicePtr
	D      int
	Tokens []int32
	Offs   []int
}

// minTapContext is the smallest context length a tap prefill asks for; tapBatchSlots bounds sequences x context length of one call (the KV the call
// allocates: 65536 slots are ~1.2 GB for Gemma-4-E4B).
const (
	minTapContext = 512
	tapBatchSlots = 65536
)

// tapContext is the context length of a tap prefill whose longest prompt has n tokens: the next power of two above n (few program shapes), at least
// minTapContext.
func tapContext(n int) int {
	c := minTapContext
	for c <= n {
		c <<= 1
	}
	return c
}

// DefaultRowBatch is the number of sequences ModelRows prefills per call when the caller gives none.
const DefaultRowBatch = 16

type sinkFn func(ctx backend.DriverContext, h backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error

func (f sinkFn) Prefill(ctx backend.DriverContext, h backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error {
	return f(ctx, h, rows, d, seq, pos, tok)
}

// ModelRows reads every token sequence in its own causal context up to the layer tapLayer and copies the rows of positions 1..len-1 into one device buffer -- device
// to device, nothing passes the host. Sequences of similar length are prefilled together, batch at a time (<= 0: DefaultRowBatch); the runner's prefix cache is
// cleared first. Every sequence must have at least 2 tokens. The caller owns X.
func ModelRows(mr *llm.ModelRunner, seqs [][]int32, tapLayer, batch int) (*Rows, error) {
	if batch <= 0 {
		batch = DefaultRowBatch
	}
	out := &Rows{Offs: []int{0}}
	for i, s := range seqs {
		if len(s) < 2 {
			return nil, fmt.Errorf("tokenrows: sequence %d has %d tokens, needs 2", i, len(s))
		}
		out.Tokens = append(out.Tokens, s[1:]...)
		out.Offs = append(out.Offs, out.Offs[i]+len(s)-1)
	}
	order := make([]int, len(seqs))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return len(seqs[order[a]]) < len(seqs[order[b]]) })
	for b0 := 0; b0 < len(order); {
		// at most batch sequences and at most tapBatchSlots context slots (sequences x context length of the call): long sequences go in smaller batches
		b1 := b0 + 1
		for b1 < len(order) && b1-b0 < batch && (b1-b0+1)*tapContext(len(seqs[order[b1]])+1) <= tapBatchSlots {
			b1++
		}
		ids := order[b0:b1]
		b0 = b1
		if err := readBatch(mr, out, seqs, ids, tapLayer, len(out.Tokens)); err != nil {
			if out.X != nil {
				_ = mr.Gpuer.Driver.Free(out.X)
			}
			return nil, err
		}
	}
	return out, nil
}

// readBatch prefills the sequences ids together and copies their rows (positions 1..len-1; the first copy of a position only, prefill tiles repeat a padded row) into
// out.X, one device copy per contiguous run of rows.
func readBatch(mr *llm.ModelRunner, out *Rows, seqs [][]int32, ids []int, tapLayer, n int) error {
	g := mr.Gpuer
	prompts := make([][]int32, len(ids))
	done := make([][]bool, len(ids))
	for b, i := range ids {
		s := seqs[i]
		// one extra token keeps the last row inside the prefill
		prompts[b] = append(append([]int32(nil), s...), s[len(s)-1])
		done[b] = make([]bool, len(s))
	}
	sink := sinkFn(func(c backend.DriverContext, h backend.DevicePtr, r, dd int, seq []int, pos, tok []int32) error {
		if out.X == nil {
			p, err := g.Driver.Alloc(int64(n) * int64(dd) * 4)
			if err != nil {
				return err
			}
			out.X, out.D = p, dd
		}
		if dd != out.D {
			return fmt.Errorf("tokenrows: tap width %d, expected %d", dd, out.D)
		}
		row := int64(dd) * 4
		// dst row of tile row k, or -1
		dst := func(k int) int {
			b, p := seq[k], int(pos[k])
			if b < 0 || b >= len(ids) || p < 1 || p >= len(done[b]) || done[b][p] {
				return -1
			}
			return out.Offs[ids[b]] + p - 1
		}
		for k := 0; k < r; {
			d0 := dst(k)
			if d0 < 0 {
				k++
				continue
			}
			k1 := k
			for k1 < r {
				d := dst(k1)
				if d != d0+(k1-k) {
					break
				}
				done[seq[k1]][pos[k1]] = true
				k1++
			}
			if err := c.Driver.MemcpyD2D(out.X, int64(d0)*row, h, int64(k)*row, int64(k1-k)*row); err != nil {
				return err
			}
			k = k1
		}
		return nil
	})
	// the tap needs only the prompt as context: a batch of full-length contexts would not fit the KV budget. Powers of two keep the program shapes few.
	longest := 0
	for _, p := range prompts {
		longest = max(longest, len(p))
	}
	ctxLen := tapContext(longest)
	prev := mr.RequestedContextLength
	mr.RequestedContextLength = ctxLen
	defer func() { mr.RequestedContextLength = prev }()
	mr.ClearPrefixCache()
	if _, err := mr.GenerateBatched(context.Background(), prompts, text.SamplingConfig{Temperature: 0, TopP: 1}, 1, nil, nil,
		&llm.BatchedExtras{ImageTokenID: -1, PrefillSink: sink, TapLayers: tapLayer}); err != nil {
		return fmt.Errorf("tokenrows: prefill of %d sequences: %w", len(ids), err)
	}
	for b, i := range ids {
		for p := 1; p < len(done[b]); p++ {
			if !done[b][p] {
				return fmt.Errorf("tokenrows: sequence %d: no row for position %d", i, p)
			}
		}
	}
	return nil
}
