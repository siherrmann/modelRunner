package blocks

import gprogram "github.com/siherrmann/gpuer/core/engine/program"

// Attention measurement tap (baseline/Attn-report.md). While AttnMassBuild is true, BuildAttentionBlock appends program.OP_ATTN_BLOCK_MASS right after the
// attention of every layer: it adds the probability mass the question rows put on each key segment (backend.AttnMassConfig) to PlannedBuffers.AttnMass. The
// op changes no activation, so the program computes exactly what it computed without the tap.
//
// Explicit parameters, no architecture assumed (AGENTS.md section 6): scale, softcap, sliding window, ring length and the K cache a layer reads
// (a KV-sharing layer reads its source layer's cache) are taken from the layer exactly as the attention op gets them; a layer with a learned attention
// sink passes the sink logits to the op (they join the denominator); QK-norm / RoPE variant need no flag because the op reads the queries AFTER them.
//
// Package state like the other transient build flags (graph building is single-threaded): the engine sets AttnMassBuild around the prefill program build and
// reads AttnMassLayers afterwards.

// AttnMassLayer describes one attention layer of the program built with the tap, in slot order.
type AttnMassLayer struct {
	Slot      int
	Layer     int // index of the model layer the tap sits in, -1 when the builder does not say (then the slot is the layer for a model with one tap per layer)
	NHeads    int
	NKVHeads  int
	HeadDim   int
	Window    int  // sliding window (0 = global)
	Ring      int  // ring slots of the K cache the layer reads (0 = linear)
	SharedKV  bool // the layer reads another layer's K cache
	KOffset   uint64
	Sink      bool // the layer has a learned attention sink (its logits join the denominator, no mass)
	Supported bool // the op is emitted for this layer (every softmax-attention layer; kept for the stored description)
}

// AttnMassBuild turns the tap on for the layers built while it is true.
var AttnMassBuild bool

// AttnMassLayers collects the layers built with the tap; the engine resets it before a build.
var AttnMassLayers []AttnMassLayer

// AttnMassCurrentLayer is the model layer a builder is emitting while the tap is on (-1: unknown). A builder whose slots are not its layers (the hybrid qwen35: no tap in the
// linear-attention layers) sets it before each layer so that the engine can stop the prefill behind the layer of the last weighted slot.
var AttnMassCurrentLayer = -1

// AttnMassTap appends the measurement op for one softmax-attention layer when the tap is on (AttnMassBuild) and returns b unchanged otherwise. It is called right
// after the attention of the layer by every builder that has softmax attention (BuildAttentionBlock: dense / Gemma / MoE / Flint; the hybrid qwen35 builder for its
// full-attention layers). A layer with a learned attention sink carries the sink logits (sinkWeightOffset, byte offset in the weights pool) into the op: they join
// the softmax denominator and receive no mass. Layers without softmax attention (DeltaNet / linear attention) never call it and get no slot.
func AttnMassTap(b *gprogram.ProgramBuilder, qOffset, kCacheOffset uint64, batch, nHeads, nKVHeads, headDim int, scale, softcap float32, window, ring int, sharedKV, hasSink bool, sinkWeightOffset uint64) *gprogram.ProgramBuilder {
	if !AttnMassBuild {
		return b
	}
	slot := len(AttnMassLayers)
	AttnMassLayers = append(AttnMassLayers, AttnMassLayer{Slot: slot, Layer: AttnMassCurrentLayer, NHeads: nHeads, NKVHeads: nKVHeads, HeadDim: headDim, Window: window,
		Ring: ring, SharedKV: sharedKV, KOffset: kCacheOffset, Supported: true, Sink: hasSink})
	if hasSink {
		return b.AttnBlockMassSink(qOffset, kCacheOffset, batch, nHeads, nKVHeads, headDim, scale, softcap, window, ring, slot, sinkWeightOffset)
	}
	return b.AttnBlockMass(qOffset, kCacheOffset, batch, nHeads, nKVHeads, headDim, scale, softcap, window, ring, slot)
}
