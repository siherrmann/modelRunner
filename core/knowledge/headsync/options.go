package headsync

import "github.com/siherrmann/modelrunner/core/modalities/llm"

// Options of Open and SyncHead.
type Options struct {
	// Model is the decoding model (GGUF path) whose states are the places; Platform "auto" (default), "cpu", "rocm", "cuda", "metal".
	Model, Platform string
	// Dir is the head store directory (head.bin, atoms.json, optional params.json).
	Dir string
	// Reset drops a store written for another model (and writes every atom again).
	Reset bool
	// BatchAtoms / MaxPlaces override the store defaults (0 = default: 32 atoms per call, 400000 places).
	BatchAtoms, MaxPlaces int
	// KVBudgetBytes is the KV budget of the model runner (0: 2 GiB).
	KVBudgetBytes int64
	// Runner, when set, is an already loaded runner of Model (knowledge.OpenRunner) the head is opened on instead of loading a second copy; Close does not close it.
	Runner *llm.ModelRunner
}
