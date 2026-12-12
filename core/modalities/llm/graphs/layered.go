package graphs

import (
	"fmt"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// TODO: add comment
func BuildLayered(
	numLayers int,
	buildPre func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder,
	buildLayer func(*gprogram.ProgramBuilder, int) *gprogram.ProgramBuilder,
	buildTail func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder,
) (gengine.LayeredPrograms, error) {
	var out gengine.LayeredPrograms

	if buildPre != nil {
		bp := gprogram.NewProgramBuilder()
		bp = buildPre(bp)
		p, err := bp.Build()
		if err != nil {
			return out, fmt.Errorf("layered pre-program: %w", err)
		}
		out.Pre = p
	}

	// LayerLimit (layerlimit.go) cuts the layer list short for the attention measurement; the layers that are built are those of the full list. A tap that is on
	// (blocks.AttnMassBuild) numbers its slots across the programs in build order, so the per-layer programs of a streamed model carry the same slots as the one program
	// of a resident model.
	nBuild := layersToBuild(numLayers)
	out.Layers = make([]*gprogram.KernelProgram, nBuild)
	defer func() { blocks.AttnMassCurrentLayer = -1 }()
	for l := 0; l < nBuild; l++ {
		blocks.AttnMassCurrentLayer = l // the measurement tap (if on) records which layer its slot is in
		bl := gprogram.NewProgramBuilder()
		bl = buildLayer(bl, l)
		p, err := bl.Build()
		if err != nil {
			return out, fmt.Errorf("layered block %d: %w", l, err)
		}
		out.Layers[l] = p
	}

	if buildTail != nil {
		bt := gprogram.NewProgramBuilder()
		bt = buildTail(bt)
		pt, err := bt.Build()
		if err != nil {
			return out, fmt.Errorf("layered tail: %w", err)
		}
		out.Tail = pt
	}

	return out, nil
}
