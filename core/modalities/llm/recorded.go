package llm

import "github.com/siherrmann/gpuer/backend"

// Compiled programs outside the layer ICB: the keys under which GenerateBatched caches them. Each program addresses fixed device
// buffers (the activation pool, the logits and top-k buffers of the call), so a key names the addresses and the row count.

// embedProgKey names a token-embedding program: the hidden-input rows it writes, the token ids it reads, and how many rows.
type embedProgKey struct {
	hidden, ids uintptr
	rows        int
}

// headPart selects which half of the decode head a program holds.
type headPart uint8

const (
	headFused  headPart = iota // final norm, LM head, top-k in one program
	headLogits                 // final norm, LM head (a memory head / grammar acts on the logits next)
	headCap                    // the bound on the final logits
	headTopK                   // top-k over the (corrected) logits
)

// headProgKey names a decode-head program: the hidden rows it reads, how many rows, which part.
type headProgKey struct {
	hidden uintptr
	rows   int
	part   headPart
}

// headSink selects the memory-head write side's program: final norm (+ rotation) into a program-owned buffer, which is the first
// slot of that program (sinkNormSlot).
const headSink headPart = 3

// headConfidence selects a block-diffusion pass's head: final norm (+ rotation), LM head, row softmax and the top-1
// of the probabilities, so each row reports its most probable token and that token's probability.
const headConfidence headPart = 4

const sinkNormSlot backend.Slot = 1
