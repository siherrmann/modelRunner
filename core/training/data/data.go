// Package data turns conversations and tool-call traces into training
// examples: token sequences plus a per-token loss weight.
//
// Tokenization is the caller's job (the tokenizer belongs to the model, and
// the application already owns it); this package deals only in token ids and in
// which of them the model should learn to produce.
package data

import (
	"fmt"
	"math/rand"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/model"
)

// Example is one training sequence. Weights[i] is the loss weight of predicting
// Tokens[i] from Tokens[:i]: 0 for prompt/system/tool-result tokens the model
// should merely read, 1 for the tokens it should learn to write, anything else
// to up- or down-weight (e.g. 2 on the tool call, 0.5 on prose).
type Example struct {
	Tokens  []int32
	Weights []float32
	// Tag is free-form provenance ("feedback", "replay", "synthetic"), used by
	// the online learner's bookkeeping.
	// SegStart, when set (len == len(Tokens)), is for every token the index of the first token of the example it belongs to: a packed batch of
	// independent examples in one sequence. Attention then lets a row see only its own segment (models with Spec.Packing).
	SegStart []int32
	Tag      string
}

// Segment is a run of tokens that is either learned (Train) or only read.
type Segment struct {
	Tokens []int32
	Train  bool
	Weight float32 // used when Train; 0 means 1
}

// FromSegments concatenates segments into one Example.
func FromSegments(segs ...Segment) Example {
	var e Example
	for _, s := range segs {
		w := float32(0)
		if s.Train {
			w = s.Weight
			if w == 0 {
				w = 1
			}
		}
		for _, t := range s.Tokens {
			e.Tokens = append(e.Tokens, t)
			e.Weights = append(e.Weights, w)
		}
	}
	return e
}

// Len is the sequence length.
func (e Example) Len() int { return len(e.Tokens) }

// Validate rejects malformed examples before they reach the graph.
func (e Example) Validate(vocab int) error {
	if len(e.Tokens) < 2 {
		return fmt.Errorf("data: example needs at least 2 tokens, has %d", len(e.Tokens))
	}
	if len(e.Weights) != len(e.Tokens) {
		return fmt.Errorf("data: %d weights for %d tokens", len(e.Weights), len(e.Tokens))
	}
	for i, t := range e.Tokens {
		if t < 0 || int(t) >= vocab {
			return fmt.Errorf("data: token %d at position %d outside vocab %d", t, i, vocab)
		}
	}
	return nil
}

// Truncate keeps at most max tokens, cutting from the front when keepTail is
// set (the end of a conversation is usually what matters) and from the back
// otherwise.
func (e Example) Truncate(max int, keepTail bool) Example {
	if max <= 0 || len(e.Tokens) <= max {
		return e
	}
	lo, hi := 0, max
	if keepTail {
		lo, hi = len(e.Tokens)-max, len(e.Tokens)
	}
	out := Example{Tokens: e.Tokens[lo:hi], Weights: e.Weights[lo:hi], Tag: e.Tag}
	if e.SegStart != nil {
		out.SegStart = make([]int32, hi-lo)
		for i := range out.SegStart {
			if s := e.SegStart[lo+i] - int32(lo); s > 0 {
				out.SegStart[i] = s
			}
		}
	}
	return out
}

// TrainedTokens is the total loss weight of the example.
func (e Example) TrainedTokens() float64 {
	var s float64
	for _, w := range e.Weights[1:] {
		s += float64(w)
	}
	return s
}

// Inputs builds the graph inputs: tokens[:n-1] predict tokens[1:], with the
// weight of each target.
func (e Example) Inputs(idsName, targetsName string) map[string]*tensor.T {
	n := len(e.Tokens) - 1
	tg := &tensor.T{Shape: []int{n}, IDs: e.Tokens[1:], Data: e.Weights[1:]}
	in := map[string]*tensor.T{idsName: tensor.Ids(e.Tokens[:n]), targetsName: tg}
	if e.SegStart != nil {
		in[SegsInput] = tensor.Ids(e.SegStart[:n])
	}
	return in
}

// FromTrainExample converts one example of the training file format into a sequence. Text segments are tokenized with enc (as ONE string,
// see FromText; bos prepends BOS); token segments, or tokens with weights or a mask, are taken as they are; tokens alone are all learned.
func FromTrainExample(ex model.TrainExample, enc Encoder, bos bool) (Example, error) {
	var e Example
	switch {
	case len(ex.Segments) > 0 && ex.Segments[0].Text != "":
		if enc == nil {
			return Example{}, fmt.Errorf("data: example has text segments but the model has no tokenizer")
		}
		segs := make([]TextSegment, len(ex.Segments))
		for i, s := range ex.Segments {
			if s.Text == "" {
				return Example{}, fmt.Errorf("data: an example mixes text segments with token segments; use one form per example")
			}
			segs[i] = TextSegment{Text: s.Text, Train: s.Train, Weight: s.Weight}
		}
		var err error
		if e, err = FromText(enc, bos, segs...); err != nil {
			return Example{}, err
		}
	case len(ex.Segments) > 0:
		segs := make([]Segment, len(ex.Segments))
		for i, s := range ex.Segments {
			if s.Text != "" {
				return Example{}, fmt.Errorf("data: an example mixes text segments with token segments; use one form per example")
			}
			segs[i] = Segment{Tokens: s.Tokens, Train: s.Train, Weight: s.Weight}
		}
		e = FromSegments(segs...)
	case len(ex.Weights) > 0:
		if len(ex.Weights) != len(ex.Tokens) {
			return Example{}, fmt.Errorf("data: weights length %d != tokens %d", len(ex.Weights), len(ex.Tokens))
		}
		e = Example{Tokens: ex.Tokens, Weights: ex.Weights}
	case len(ex.Mask) > 0:
		if len(ex.Mask) != len(ex.Tokens) {
			return Example{}, fmt.Errorf("data: mask length %d != tokens %d", len(ex.Mask), len(ex.Tokens))
		}
		e = Example{Tokens: ex.Tokens, Weights: make([]float32, len(ex.Tokens))}
		for i, m := range ex.Mask {
			if m {
				e.Weights[i] = 1
			}
		}
	default:
		e = Example{Tokens: ex.Tokens, Weights: make([]float32, len(ex.Tokens))}
		for i := range e.Weights {
			e.Weights[i] = 1
		}
	}
	e.Tag = ex.Tag
	return e, nil
}

// FromTrainExamples converts every example (see FromTrainExample); the error names the failing example.
func FromTrainExamples(exs []model.TrainExample, enc Encoder, bos bool) ([]Example, error) {
	out := make([]Example, len(exs))
	for i, ex := range exs {
		e, err := FromTrainExample(ex, enc, bos)
		if err != nil {
			return nil, fmt.Errorf("example %d: %w", i, err)
		}
		out[i] = e
	}
	return out, nil
}

// Shuffled returns a permutation of ds without modifying it.
func Shuffled(ds []Example, rng *rand.Rand) []Example {
	out := append([]Example(nil), ds...)
	rng.Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	return out
}

// SegsInput is the graph input name that carries the per-row segment start of a packed example (arch.InSegs).
const SegsInput = "segs"

// Pack concatenates examples into sequences of at most maxTokens tokens (greedy, in order; an example is never split, and one longer than
// maxTokens stays alone). Every example keeps its own attention segment, and the first token of each segment carries no loss weight
// (it would be predicted from the previous example's last token).
func Pack(exs []Example, maxTokens int) []Example {
	var out []Example
	var cur Example
	flush := func() {
		if len(cur.Tokens) > 0 {
			out = append(out, cur)
			cur = Example{}
		}
	}
	for _, e := range exs {
		if len(cur.Tokens) > 0 && len(cur.Tokens)+len(e.Tokens) > maxTokens {
			flush()
		}
		start := intconv.To[int32](len(cur.Tokens))
		for i := range e.Tokens {
			w := e.Weights[i]
			if i == 0 {
				w = 0
			}
			cur.Tokens = append(cur.Tokens, e.Tokens[i])
			cur.Weights = append(cur.Weights, w)
			cur.SegStart = append(cur.SegStart, start)
		}
		cur.Tag = e.Tag
	}
	flush()
	return out
}
