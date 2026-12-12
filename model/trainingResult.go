package model

import "math"

// StepInfo reports one optimizer step.
type StepInfo struct {
	Step     int
	Steps    int // total steps of the run (0 when unknown)
	LR       float64
	Loss     float64 // mean loss per trained token over the accumulation window
	GradNorm float64 // before clipping
	Tokens   float64 // trained-token weight in the window
}

// TrainResult summarizes a training run.
type TrainResult struct {
	Steps     int     `json:"steps"`
	FirstLoss float64 `json:"firstLoss"` // loss of the first optimizer step
	LastLoss  float64 `json:"lastLoss"`  // loss of the last optimizer step
	Skipped   int     `json:"skipped"`   // examples rejected (bad token ids, non-finite loss)
	// EvalBefore / EvalAfter score the evaluation examples (zero without them).
	EvalBefore  EvalResult `json:"evalBefore"`
	EvalAfter   EvalResult `json:"evalAfter"`
	Adapter     string     `json:"adapter,omitempty"`     // the adapter file written
	Interrupted bool       `json:"interrupted,omitempty"` // the context was cancelled; the adapter holds what was trained so far
}

// EvalResult scores a set of examples.
type EvalResult struct {
	Loss     float64 `json:"loss"`     // mean cross-entropy (nats) per trained token
	Accuracy float64 `json:"accuracy"` // fraction of trained tokens whose argmax is the target
	Tokens   float64 `json:"tokens"`
}

// Perplexity is exp(Loss).
func (r EvalResult) Perplexity() float64 { return math.Exp(r.Loss) }

// ExampleScore is the score of one example: teacher-forced loss summed over its trained tokens, the trained-token weight and the correctly
// predicted tokens.
type ExampleScore struct {
	Loss    float64 `json:"loss"`
	Tokens  float64 `json:"tokens"`
	Correct float64 `json:"correct"`
}

// LearnReport is the outcome of one gated online update.
type LearnReport struct {
	Accepted      bool    `json:"accepted"`
	Reason        string  `json:"reason,omitempty"`
	FreshBefore   float64 `json:"fresh_before"` // loss on the fresh examples
	FreshAfter    float64 `json:"fresh_after"`
	HoldoutBefore float64 `json:"holdout_before"`
	HoldoutAfter  float64 `json:"holdout_after"`
	Steps         int     `json:"steps"`
	Fresh         int     `json:"fresh"`                // fresh examples learned
	Checkpoint    string  `json:"checkpoint,omitempty"` // id of the committed checkpoint when Accepted
}

// TrainModelInfo describes the architecture a model opened for training has.
type TrainModelInfo struct {
	Name                      string
	Vocab, Hidden, Layers     int
	Heads, KVHeads, HeadDim   int
	FFN                       int
	Norm                      string
	QKNorm, PostAttn, PostFFN bool
	QKVBias, Tied             bool
	AttnSoftcap, FinalSoftcap float32
	RopeTheta                 float64
	Device                    string // "cpu" or the gpuer device name
}

// BenchResult is the outcome of BenchAdapter.
type BenchResult struct {
	SecondsPerSeq   float64 `json:"secondsPerSeq"`
	TokensPerSecond float64 `json:"tokensPerSecond"`
	Seqs            int     `json:"seqs"`
	Tokens          int     `json:"tokens"`
	Report          string  `json:"report"` // human-readable details: per-sequence times, device counters, the profiled sequence
}

// Choice is a decision among fixed options: P[i] is the probability of Options[i]; the probabilities sum to 1.
type Choice struct {
	Options []string  `json:"options"`
	P       []float64 `json:"p"`
}

// Best returns the index and probability of the most likely option.
func (c Choice) Best() (int, float64) {
	best := 0
	for i, p := range c.P {
		if p > c.P[best] {
			best = i
		}
	}
	if len(c.P) == 0 {
		return -1, 0
	}
	return best, c.P[best]
}
