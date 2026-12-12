package graphs

import (
	"fmt"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
)

// SplitProgram cuts a straight-line program into consecutive programs of at most
// maxOps ops each. Every op addresses the activation and weight pools by absolute
// offsets and the pools persist between replays, so running the parts one after
// the other computes exactly what the whole program would. It exists because a
// compiled replay of a very large program (tens of thousands of commands, as a
// 1024x1024 FLUX step) can exceed what the driver's graph builder handles in one
// piece.
func SplitProgram(prog *gprogram.KernelProgram, maxOps int) ([]*gprogram.KernelProgram, error) {
	if prog == nil || prog.Len() == 0 {
		return nil, fmt.Errorf("SplitProgram: empty program")
	}
	if maxOps <= 0 {
		return nil, fmt.Errorf("SplitProgram: maxOps %d", maxOps)
	}
	ops := prog.Ops()
	var parts []*gprogram.KernelProgram
	for start := 0; start < len(ops); start += maxOps {
		end := min(start+maxOps, len(ops))
		p, err := gprogram.NewProgramBuilder().AppendRaw(ops[start:end]...).Build()
		if err != nil {
			return nil, err
		}
		parts = append(parts, p)
	}
	return parts, nil
}
