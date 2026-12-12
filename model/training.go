package model

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"time"
)

// TrainSegment is a run of one example that is either learned (Train) or only read (prompt, tool results). It is text, tokenized with the
// model's own tokenizer, or tokens; one example uses one form for all its segments. Weight up- or down-weights a learned segment (0 = 1).
type TrainSegment struct {
	Text   string  `json:"text,omitempty"`
	Tokens []int32 `json:"tokens,omitempty"`
	Train  bool    `json:"train"`
	Weight float32 `json:"weight,omitempty"`
}

// TrainExample is one training or evaluation sequence, and one line of a training JSONL file. It carries either Segments, or Tokens with
// per-token Weights (loss weight of predicting Tokens[i] from Tokens[:i]) or a boolean Mask (true = learned); Tokens alone learns every
// token. Tag is free-form provenance ("feedback", "replay").
type TrainExample struct {
	Segments []TrainSegment `json:"segments,omitempty"`
	Tokens   []int32        `json:"tokens,omitempty"`
	Weights  []float32      `json:"weights,omitempty"`
	Mask     []bool         `json:"mask,omitempty"`
	Tag      string         `json:"tag,omitempty"`
}

// ReadTrainExamples reads a JSONL file of TrainExample lines (empty lines are skipped).
func ReadTrainExamples(path string) ([]TrainExample, error) {
	f, err := os.Open(path) // #nosec G304 -- the caller names its own data file
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []TrainExample
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	for line := 1; sc.Scan(); line++ {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var ex TrainExample
		if err := json.Unmarshal(sc.Bytes(), &ex); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, line, err)
		}
		out = append(out, ex)
	}
	return out, sc.Err()
}

// LoRAOptions shapes a NEW adapter (an existing one keeps its own shape).
type LoRAOptions struct {
	Rank     int      // default 8
	Alpha    float64  // default 16
	Targets  []string // projection name substrings, or "all" (default attn_q, attn_v)
	MinLayer int      // first adapted layer; the frozen layers below are cached per example
	Seed     int64
}

// DefaultLoRAOptions is rank 8, alpha 16 on the attention Q and V projections of every layer.
func DefaultLoRAOptions() LoRAOptions {
	return LoRAOptions{Rank: 8, Alpha: 16, Targets: []string{"attn_q", "attn_v"}, Seed: 1}
}

// FrozenCacheOptions sizes the cache of the frozen layers below LoRAOptions.MinLayer (0 = off).
type FrozenCacheOptions struct {
	DeviceMB int // per-example cache on the device
	HostMB   int // host tier: boundaries of every example stay in RAM, later epochs skip the frozen layers
}

// DefaultFrozenCacheOptions is 1.5 GB on the device and 6 GB on the host.
func DefaultFrozenCacheOptions() FrozenCacheOptions {
	return FrozenCacheOptions{DeviceMB: 1536, HostMB: 6144}
}

// LRSchedule shapes the learning rate over a training run. Both ramp up linearly over TrainOptions.Warmup steps.
type LRSchedule string

const (
	// LR_SCHEDULE_COSINE decays from LR along a half cosine to LR*MinLRFrac at the last step: the default for real fine-tunes, the low
	// rate at the end settles the adapter.
	LR_SCHEDULE_COSINE LRSchedule = "cosine"
	// LR_SCHEDULE_CONSTANT keeps LR after the warmup: short runs, overfitting checks, and runs that are continued later.
	LR_SCHEDULE_CONSTANT LRSchedule = "constant"
)

// ParseLRSchedule parses "cosine" or "constant" ("" is cosine).
func ParseLRSchedule(s string) (LRSchedule, error) {
	switch LRSchedule(s) {
	case "", LR_SCHEDULE_COSINE:
		return LR_SCHEDULE_COSINE, nil
	case LR_SCHEDULE_CONSTANT:
		return LR_SCHEDULE_CONSTANT, nil
	}
	return "", fmt.Errorf("unknown learning-rate schedule %q (cosine, constant)", s)
}

// TrainOptions configures a training run (CreateAdapter; the facade sets Out to Adapter.Path). Start from DefaultTrainOptions.
type TrainOptions struct {
	Out    string // adapter file to write (required)
	Resume string // continue from this adapter instead of a new one
	// AutoResume continues from Out and its resume state (Out + ".state.json") when both exist and describe the same run.
	AutoResume bool
	LoRA       LoRAOptions
	Frozen     FrozenCacheOptions

	LR          float64    // peak learning rate
	Schedule    LRSchedule // shape of the learning rate after the warmup ("" = cosine)
	MinLRFrac   float64    // cosine: the rate at the last step as a fraction of LR
	Warmup      int        // warmup steps
	Epochs      int
	Batch       int // examples per optimizer step
	MaxLen      int // truncate sequences to this many tokens
	Clip        float64
	WeightDecay float64
	Checkpoint  bool // activation checkpointing
	BOS         bool // prepend BOS to text examples
	Seed        int64
	Pack        int // pack independent examples into sequences of up to this many tokens (models that support packing), 0 = off
	SaveEvery   int // write the adapter and its resume state every N batches, 0 = only at the end

	// OnStep, when set, is called after every optimizer step.
	OnStep func(StepInfo)
}

// DefaultTrainOptions are the defaults of `runner create adapter`.
func DefaultTrainOptions() TrainOptions {
	return TrainOptions{
		Out: "adapter.safetensors", LoRA: DefaultLoRAOptions(), Frozen: DefaultFrozenCacheOptions(),
		LR: 2e-4, Schedule: LR_SCHEDULE_COSINE, MinLRFrac: 0.1, Warmup: 5, Epochs: 2, Batch: 4, MaxLen: 512, Clip: 1, Checkpoint: true, Seed: 1,
	}
}

// LearnOptions configures one gated online update (LearnAdapter): train on fresh examples mixed with replay of older ones, then keep the
// update only if the fresh loss dropped by MinGain and the holdout loss rose by at most MaxRegress. Start from DefaultLearnOptions.
type LearnOptions struct {
	Store  string // checkpoint store directory (required)
	Base   string // id of the model the adapter belongs to (required)
	Note   string // stored with the checkpoint
	Source string // checkpoint source, default "online"
	LoRA   LoRAOptions
	Frozen FrozenCacheOptions

	MaxFresh    int           // most fresh examples learned in one update
	MaxReplay   int           // most replayed examples
	Steps       int           // optimizer steps
	Budget      time.Duration // stop taking steps after this long, 0 = no limit (the gate evaluation comes on top)
	ReplayRatio float64       // replayed examples mixed in per fresh example
	LR          float64
	MaxLen      int     // examples longer than this many tokens are skipped
	MaxRegress  float64 // largest holdout loss increase tolerated (nats/token)
	MinGain     float64 // smallest fresh loss drop worth keeping (nats/token)
	BOS         bool
	Seed        int64

	// Log, when set, receives a line per phase and step.
	Log func(format string, args ...any)
}

// DefaultLearnOptions are the defaults of `runner learn adapter`.
func DefaultLearnOptions() LearnOptions {
	return LearnOptions{
		Source: "online", LoRA: DefaultLoRAOptions(), Frozen: DefaultFrozenCacheOptions(),
		MaxFresh: 16, MaxReplay: 64, Steps: 8, ReplayRatio: 0.5, LR: 5e-4, MaxLen: 4096, MaxRegress: 0.05, MinGain: 0.005, Seed: 1,
	}
}

// BenchOptions configures BenchAdapter, the training throughput benchmark: packed sequences cut from a text, LoRA steps timed per
// sequence. Start from DefaultBenchOptions.
type BenchOptions struct {
	Text       string // corpus the sequences are cut from ("" = a built-in paragraph)
	Tokens     int    // tokens per sequence
	Seqs       int    // measured sequences
	Warm       int    // warm-up sequences (not measured)
	Batch      int    // sequences per optimizer step
	ExampleLen int    // tokens per packed example (models that support packing)
	MaxSteps   int    // stop after this many optimizer steps, 0 = all sequences
	Checkpoint bool
	Profile    bool // one extra sequence with a per-op-kind time table (device synced after every node)
	LoRA       LoRAOptions
	Frozen     FrozenCacheOptions
}

// DefaultBenchOptions are the defaults of `runner bench adapter`.
func DefaultBenchOptions() BenchOptions {
	return BenchOptions{
		Tokens: 3000, Seqs: 3, Warm: 1, Batch: 2, ExampleLen: 600, Checkpoint: true, Frozen: DefaultFrozenCacheOptions(),
		LoRA: LoRAOptions{Rank: 16, Alpha: 32, Targets: []string{"attn_q", "attn_k", "attn_v", "attn_output"}, Seed: 1},
	}
}
