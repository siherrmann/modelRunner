package graphs

import (
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// ToVMQuant maps a backend quant type to its VM opcode equivalent.
//
// Alias for blocks.ToVMQuant rather than a second copy of the same switch:
// this package builds every layer through graph/blocks, so the two must agree
// by construction, and they were byte-identical duplicates until round 3.
var ToVMQuant = blocks.ToVMQuant
