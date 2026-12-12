package fit

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/autograd"
	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/model"
)

// Evaluate scores ds without touching gradients. Loss is the headline number,
// but for anything that matters measure task success too -- loss can fall while
// the task gets worse.
func Evaluate(m *arch.Model, ds []data.Example, maxLen int) (model.EvalResult, error) {
	_, r, err := EvaluateEach(m, ds, maxLen)
	return r, err
}

// EvaluateEach is Evaluate that also returns the score of every example (same order as ds; examples without trained tokens score 0).
// The log-probabilities are computed on the device by the training graph's cross-entropy ops, exactly as for training.
func EvaluateEach(m *arch.Model, ds []data.Example, maxLen int) ([]model.ExampleScore, model.EvalResult, error) {
	var sum, tok, correct float64
	each := make([]model.ExampleScore, len(ds))
	prevLen := -1
	for di, ex := range ds {
		if maxLen > 0 {
			ex = ex.Truncate(maxLen, true)
		}
		if err := ex.Validate(m.Spec.Vocab); err != nil {
			return nil, model.EvalResult{}, err
		}
		if ex.TrainedTokens() == 0 {
			continue
		}
		if ex.Len() != prevLen {
			trimDevice(m)
			prevLen = ex.Len()
		}
		inputs := arch.InputsOf(m, ex)
		run, err := m.Graph.Forward(inputs, []string{arch.OutLoss}, autograd.Options{Checkpoint: true, Device: m.Device, Frozen: m.Frozen})
		if err != nil {
			return nil, model.EvalResult{}, err
		}
		l := float64(run.Value(arch.OutLoss).Host()[0])
		sum += l
		run.Close()
		tok += m.Head.LastWeight
		correct += m.Head.LastCorrect
		each[di] = model.ExampleScore{Loss: l, Tokens: m.Head.LastWeight, Correct: m.Head.LastCorrect}
	}
	if tok == 0 {
		return nil, model.EvalResult{}, fmt.Errorf("train: evaluation set has no trained tokens")
	}
	trimDevice(m)
	return each, model.EvalResult{Loss: sum / tok, Accuracy: correct / tok, Tokens: tok}, nil
}

// NextTokenProbs runs one forward pass over prompt and returns the probabilities of the candidate next tokens ids, renormalized over the
// candidates (a softmax of their logits): the model's choice among a fixed set of answers, without generating.
func NextTokenProbs(m *arch.Model, prompt []int32, ids []int32) ([]float64, error) {
	if len(prompt) == 0 || len(ids) == 0 {
		return nil, fmt.Errorf("train: NextTokenProbs needs a prompt and candidates")
	}
	in := map[string]*tensor.T{
		arch.InIDs:     tensor.Ids(prompt),
		arch.InTargets: {Shape: []int{len(prompt)}, IDs: make([]int32, len(prompt)), Data: make([]float32, len(prompt))},
	}
	run, err := m.Graph.Forward(in, []string{arch.OutLogits1}, autograd.Options{Checkpoint: true, Device: m.Device})
	if err != nil {
		return nil, err
	}
	defer run.Close()
	lg := run.Value(arch.OutLogits1).Host()
	out := make([]float64, len(ids))
	top := math.Inf(-1)
	for i, id := range ids {
		if id < 0 || int(id) >= len(lg) {
			return nil, fmt.Errorf("train: candidate token %d is outside the vocabulary of %d", id, len(lg))
		}
		out[i] = float64(lg[id])
		top = math.Max(top, out[i])
	}
	var sum float64
	for i := range out {
		out[i] = math.Exp(out[i] - top)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out, nil
}

// Greedy decodes up to maxNew tokens by repeatedly running the model on the
// whole sequence (no KV cache: this is a correctness check, not the inference
// path). It stops early on any token in stop.
func Greedy(m *arch.Model, prompt []int32, maxNew int, stop map[int32]bool) ([]int32, error) {
	seq := append([]int32(nil), prompt...)
	var out []int32
	for i := 0; i < maxNew; i++ {
		in := map[string]*tensor.T{
			arch.InIDs:     tensor.Ids(seq),
			arch.InTargets: {Shape: []int{len(seq)}, IDs: make([]int32, len(seq)), Data: make([]float32, len(seq))},
		}
		run, err := m.Graph.Forward(in, []string{arch.OutLogits1}, autograd.Options{Checkpoint: true, Device: m.Device})
		if err != nil {
			return out, err
		}
		lg := append([]float32(nil), run.Value(arch.OutLogits1).Host()...)
		run.Close()
		best := 0
		for j, v := range lg {
			if v > lg[best] {
				best = j
			}
		}
		tok := int32(best)
		out = append(out, tok)
		seq = append(seq, tok)
		if stop[tok] {
			break
		}
	}
	return out, nil
}

// trimDevice hands the device's pooled buffers back. A forward-only pass over a long sequence
// leaves the pool full of buffers sized for it; a training step needs different (larger) ones, and
// on a card that is nearly full the driver then oversubscribes into system memory, which makes the
// step many times slower instead of failing.
func trimDevice(m *arch.Model) {
	if t, ok := m.Device.(interface{ TrimPool() }); ok {
		t.TrimPool()
	}
}
