// Package brain is the endless-conversation brain, thin since W5.4: Endless (the text-reader turn loop over the user/global streams, principal
// activation), the implementations of the model-bound interfaces of the memory parts (brain_models.go: filler.Encoder/Detokenizer, caller.Tokenizer,
// worker.Generator/Replayer/AdapterSlots) and the wiring of filler, caller and worker to the Endless (brain_work.go). Writing lives in memory/filler, reading
// in memory/caller, background work (idle summaries, compaction, monitors, rollback stages, adapters, the learning cycle) in memory/worker.
//
// It was split out of modalities/llm (design history: _quarantine/archived-V2/W8/plans/memory-brain-split-design.md). The direction is memory/brain -> modalities/llm -> gpuer:
// the brain creates llm.AdapterSlots itself and registers its draft provider with ModelRunner.AttachBrain; llm never imports the brain and
// imports no memory package at all (the KV/device reader, FlintMemory and the far-field attention were removed in W1 of memory V2). See
// memory/README.md ("Hooks between modalities/llm and memory/brain").
package brain
