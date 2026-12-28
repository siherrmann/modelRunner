package blocks

import (
	gengine "github.com/siherrmann/gpuer/core/engine"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// AddLoRA appends the low-rank adapter branch of one projection,
//
//	out += B (A in)        A [rank, inDim], B [outDim, rank]  (fp32, in the LoRA pool)
//
// right after the projection wrote `out`. It is a no-op (emits nothing) when the layer has no
// adapter slot for role, so a model loaded without LoRA support compiles to exactly the program
// it always did. The three ops are existing program ops: the matrices live in
// PlannedBuffers.LoRA at fixed offsets, so an adapter is installed, replaced or cleared by
// uploading to that buffer and no program is ever recompiled. A zero B makes the branch an
// exact no-op, which is also how an adapter is cleared.
//
// in is the SAME activation buffer the base projection read (after any activation rotation),
// which is what the trainer's adapter was fitted against.
func AddLoRA(b *gprogram.ProgramBuilder, mem gengine.ActivationMemoryPlan, layout gkvcache.TransformerWeightsLayout,
	role string, in, out uint64, batch int) *gprogram.ProgramBuilder {
	return AddLoRARows(b, mem, layout, role, in, out, batch, 0, layout.LoRA[role].Out)
}

// AddLoRARows is AddLoRA for count of the projection's outputs starting at first: a fused projection whose parts are computed separately
// gets one branch per part, all of the same adapter.
func AddLoRARows(b *gprogram.ProgramBuilder, mem gengine.ActivationMemoryPlan, layout gkvcache.TransformerWeightsLayout,
	role string, in, out uint64, batch, first, count int) *gprogram.ProgramBuilder {
	if !layout.HasLoRA(role) {
		return b
	}
	s := layout.LoRA[role]
	rows := batch
	if rows < 1 {
		rows = 1
	}
	b = b.LoRAGEMM(in, s.AOff, mem.LoRATmp, rows, s.In, layout.LoRARank)
	b = b.LoRAGEMM(mem.LoRATmp, s.BOff+intconv.To[uint64](first*layout.LoRARank), mem.LoRADelta, rows, layout.LoRARank, count)
	return b.ResidualAdd(out, mem.LoRADelta, out, rows*count, 1.0)
}
