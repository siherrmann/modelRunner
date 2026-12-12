// Package knowledge is the model side of the three-part split Miner / modelrunner / app (plans/three-layer-split.md): the model runner only RUNS and CONFIGURES models, and it
// speaks plain data -- strings, slices, maps, small structs of the standard library -- never a type of the miner, which it must not import (depguard_test.go).
//
// The sub-packages are the functions an application needs around a knowledge store:
//
//	embedder   texts -> unit vectors (EmbeddingGemma 2: document / query / similarity prefixes, batching)
//	entities   texts -> entity spans (gliner-x-base: byte offsets, label, score)
//	selector   question + candidate texts -> the candidates ranked by the attention of the question tokens (promptless selection; fills the KV cache correctly for it)
//	headsync   atoms (hash, text) -> the memory head of a decoding model (write new, keep live, retract vanished, restore returning)
//	tokenrows  texts / a question -> token ids + contextual rows of a layer, on the host (the selection over them lives in the miner, core/recall)
//	answerer   prompts -> greedy answers (chat template + the compiled batched decode), optionally reading a memory head
//
// Every function runs on the compiled execution path of the platform (ICB / HIP graph); the only host work is ranking and sums over a few hundred numbers. Architecture-specific
// behaviour is configuration (selector.Config, the model file's own metadata), never a default of this code.
package knowledge
