package arch

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/training/ops"
)

// Rotation describes a Hadamard-folded checkpoint (Prism ternary Bonsai): every
// listed weight was multiplied offline by a normalised Walsh-Hadamard rotation of
// its input dimension, so the activation feeding it must be rotated the same way,
// and the token embedding (stored in the rotated basis) is rotated back.
type Rotation struct {
	Block int
	// Signs holds the +-1 vector for each input width the checkpoint uses.
	Signs map[int][]float32
	// Folded is the set of GGUF weight names whose input must be rotated.
	Folded map[string]bool
	// GroupedPerm is the packed delta-net value-head gather (hd | nk<<12 | rep<<22)
	// applied to the delta-net output before the ssm_out rotation; 0 for none.
	GroupedPerm uint32
	// InverseEmbed: the token embedding is stored rotated and must be rotated back.
	InverseEmbed bool
}

func (r *Rotation) hadamard(name string, width int, mode, perm uint32) (*ops.Hadamard, error) {
	signs, ok := r.Signs[width]
	if !ok {
		return nil, fmt.Errorf("rotation: no sign vector for width %d", width)
	}
	return &ops.Hadamard{Name: name, Block: r.Block, Mode: mode, Signs: signs, Perm: perm}, nil
}

// Rotate rotates x (width columns) when the consumer weight is folded; otherwise
// it returns x unchanged, so architectures without folding are untouched.
func (c *Ctx) Rotate(weight, x string, width int) string {
	return c.rotate(weight, x, width, 0)
}

// RotateGrouped is Rotate with the delta-net value-head permutation.
func (c *Ctx) RotateGrouped(weight, x string, width int) string {
	r := c.Spec.Rot
	if r == nil {
		return x
	}
	return c.rotate(weight, x, width, r.GroupedPerm)
}

func (c *Ctx) rotate(weight, x string, width int, perm uint32) string {
	r := c.Spec.Rot
	if r == nil || !r.Folded[weight] {
		return x
	}
	h, err := r.hadamard("rot."+weight, width, ops.HadamardSignsBefore, perm)
	if err != nil {
		c.fail(err)
		return x
	}
	return c.B.Add(h, "rot."+weight, x)
}

// UnrotateEmbedding rotates the looked-up embedding rows back to the model basis.
func (c *Ctx) UnrotateEmbedding(embed string) string {
	r := c.Spec.Rot
	if r == nil || !r.InverseEmbed {
		return embed
	}
	h, err := r.hadamard("rot.embed", c.Spec.Hidden, ops.HadamardSignsAfter, 0)
	if err != nil {
		c.fail(err)
		return embed
	}
	return c.B.Add(h, "embed_unrotated", embed)
}
