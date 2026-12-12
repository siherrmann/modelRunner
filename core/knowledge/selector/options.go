package selector

import "github.com/siherrmann/modelrunner/core/modalities/llm"

// Options of Open. Only Model is required.
type Options struct {
	// Model is the decoding model (GGUF path). Any model the attention tap supports works (dense, sliding window, GQA, hybrid, sinks); a model that streams layers is measured too (the per-layer programs carry the tap).
	Model string
	// Platform is "auto" (default), "cpu", "rocm", "cuda" or "metal".
	Platform string
	// ConfigPath is the head configuration (JSON of Config). Default: <Model>.attn.json next to the GGUF; if that does not exist the automatic head choice of a measured
	// head profile <Model>.rheads.json is used; if neither exists Open fails with ErrNotCalibrated (no silent default): the application calibrates the model (NewCalibrator) and opens again.
	ConfigPath string
	// Config is the head configuration itself (instead of a file); it wins over ConfigPath and the profile.
	Config *Config
	// KVBudgetBytes is the KV budget of the model runner (0: 4 GiB). The KV format is the runner's default (q8_0).
	KVBudgetBytes int64
	// Runner, when set, is an already loaded runner of Model (knowledge.OpenRunner) the selection borrows instead of loading a second copy; Close does not close it. One call at
	// a time must reach it (the selection holds its own lock, an application that decodes on the same runner serialises the two).
	Runner *llm.ModelRunner
	// MaxCandidates is the pool: only the first MaxCandidates candidates are measured (0: DefaultMaxCandidates); further candidates are not ranked and not returned.
	MaxCandidates int
	// AtomCapTokens cuts every candidate to its first tokens in the measuring prompt (0: DefaultAtomCapTokens).
	AtomCapTokens int
}
