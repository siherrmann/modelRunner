package graphs

import (
	"fmt"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// Stack is the forward pass of a model for one dispatch shape, from the embedded rows to the input of the final norm. Every
// architecture is described by one, and everything that runs layers builds its programs from it: a model whose weights are all in
// VRAM runs the single program of Emit, a model that streams part of them the per-layer programs of Layered. An architecture that
// has a Stack therefore supports both.
//
// The pieces of a stack may share state (Inkling's block bank moves across layers), so a Stack is built once, in order.
type Stack struct {
	NumLayers int // layer applications; a looped model applies a layer more than once
	// LayerOf is the weight layer of each application, nil when application l runs layer l.
	LayerOf []int
	// Pre emits what runs once before the first layer, Tail what runs once after the last (nil = nothing). Both may read weights
	// of the resident region only.
	Pre, Tail func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder
	// Layer emits application l.
	Layer func(b *gprogram.ProgramBuilder, l int) *gprogram.ProgramBuilder
	// Err reports what went wrong while emitting, such as a missing weight (nil = nothing can).
	Err func() error
}

// failed is the error of the pieces emitted so far.
func (s Stack) failed() error {
	if s.Err == nil {
		return nil
	}
	return s.Err()
}

// Emit appends the whole pass to b.
func (s Stack) Emit(b *gprogram.ProgramBuilder) (*gprogram.ProgramBuilder, error) {
	if s.NumLayers == 0 {
		return b, s.failed()
	}
	if s.Pre != nil {
		b = s.Pre(b)
	}
	defer func() { blocks.AttnMassCurrentLayer = -1 }()
	for l := 0; l < layersToBuild(s.NumLayers); l++ {
		blocks.AttnMassCurrentLayer = l // the measurement tap (if on) records which layer its slot is in
		b = s.Layer(b, l)
		if err := s.failed(); err != nil {
			return b, fmt.Errorf("layer %d: %w", l, err)
		}
	}
	if s.Tail != nil {
		b = s.Tail(b)
	}
	return b, s.failed()
}

// Layered builds one program per layer application. LayerLimit (layerlimit.go) cuts the list short like the single program; a
// measurement tap that is on (blocks.AttnMassBuild) numbers its slots across the programs in build order, so they are the same as in
// the single program.
func (s Stack) Layered() (gengine.LayeredPrograms, error) {
	out := gengine.LayeredPrograms{Layers: make([]*gprogram.KernelProgram, layersToBuild(s.NumLayers))}
	if s.NumLayers == 0 {
		return out, s.failed()
	}
	build := func(what string, emit func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder) (*gprogram.KernelProgram, error) {
		if emit == nil {
			return nil, nil
		}
		p, err := emit(gprogram.NewProgramBuilder()).Build()
		if err == nil {
			err = s.failed()
		}
		if err != nil {
			return nil, fmt.Errorf("layered %s: %w", what, err)
		}
		return p, nil
	}
	var err error
	if out.Pre, err = build("pre-program", s.Pre); err != nil {
		return out, err
	}
	defer func() { blocks.AttnMassCurrentLayer = -1 }()
	for l := range out.Layers {
		blocks.AttnMassCurrentLayer = l
		out.Layers[l], err = build(fmt.Sprintf("block %d", l), func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder { return s.Layer(b, l) })
		if err != nil {
			return out, err
		}
	}
	if s.LayerOf != nil {
		out.LayerOf = s.LayerOf[:len(out.Layers)]
	}
	out.Tail, err = build("tail", s.Tail)
	return out, err
}

// pinnedSplit is the pinned-row split of layer l's feed-forward weights, nil when it has none.
func pinnedSplit(pinned map[int]blocks.FFNPinnedSplit, l int) *blocks.FFNPinnedSplit {
	if p, ok := pinned[l]; ok {
		return &p
	}
	return nil
}
