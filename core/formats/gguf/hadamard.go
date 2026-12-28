package gguf

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// Hadamard reads the "prism.hadamard.*" metadata of a Hadamard-folded checkpoint (nil, nil when the checkpoint is not folded). It checks
// what every engine relies on: the transform, sign mode and axis are the supported ones, the sign vectors add up to sign_values, every
// width is a multiple of the smallest block in use, and only token_embd.weight is stored inverse-rotated. Each folded weight gets its block size: its
// entry of block_sizes (version 3), or block_size where that entry is 0 or the list is absent.
func (r *Reader) Hadamard() (*formats.Hadamard, error) {
	block, ok := r.GetMetadataUint32("prism.hadamard.block_size")
	if !ok {
		return nil, nil
	}
	if tr, _ := r.GetMetadataString("prism.hadamard.transform"); tr != "" && tr != "normalized-sylvester-walsh-hadamard" {
		return nil, fmt.Errorf("hadamard: unsupported transform %q", tr)
	}
	if mode, _ := r.GetMetadataString("prism.hadamard.sign_mode"); mode != "" && mode != "explicit" {
		return nil, fmt.Errorf("hadamard: unsupported sign_mode %q", mode)
	}
	if axis, _ := r.GetMetadataString("prism.hadamard.axis"); axis != "" && axis != "input-last-dimension" {
		return nil, fmt.Errorf("hadamard: unsupported axis %q", axis)
	}
	widths, okW := r.GetMetadataUint32Slice("prism.hadamard.sign_widths")
	values, okV := r.GetMetadataUint32Slice("prism.hadamard.sign_values")
	if !okW || !okV {
		return nil, fmt.Errorf("hadamard: sign_widths/sign_values missing")
	}
	h := &formats.Hadamard{Block: int(block), Signs: map[int][]float32{}, Folded: map[string]bool{}}
	names, _ := r.GetMetadataStringSlice("prism.hadamard.weight_names")
	blocks, hasBlocks := r.GetMetadataUint32Slice("prism.hadamard.block_sizes")
	if hasBlocks && len(blocks) != len(names) {
		return nil, fmt.Errorf("hadamard: block_sizes has %d entries for %d weight names", len(blocks), len(names))
	}
	smallest := block
	h.Blocks = make(map[string]int, len(names))
	for i, n := range names {
		h.Folded[n] = true
		h.Blocks[n] = int(block)
		if hasBlocks && blocks[i] != 0 {
			if b := int(blocks[i]); b&(b-1) != 0 {
				return nil, fmt.Errorf("hadamard: block size %d of %s is no power of two", b, n)
			}
			h.Blocks[n] = int(blocks[i])
			smallest = min(smallest, blocks[i])
		}
	}
	off := 0
	for _, w := range widths {
		if smallest == 0 || w%smallest != 0 || off+int(w) > len(values) {
			return nil, fmt.Errorf("hadamard: input width %d is not a multiple of the block size %d or overruns the %d sign values", w, smallest, len(values))
		}
		sv := make([]float32, w)
		for i := range sv {
			sv[i] = float32(intconv.Wrap[int32](values[off+i]))
		}
		h.Signs[int(w)] = sv
		h.Widths = append(h.Widths, int(w))
		off += int(w)
	}
	if off != len(values) {
		return nil, fmt.Errorf("hadamard: sign_values has %d entries, sign_widths sum to %d", len(values), off)
	}
	inv, _ := r.GetMetadataStringSlice("prism.hadamard.inverse_weight_names")
	for _, n := range inv {
		if n != "token_embd.weight" {
			return nil, fmt.Errorf("hadamard: prism.hadamard.inverse_weight_names lists %q (only token_embd.weight is handled)", n)
		}
		h.InverseEmbed = true
	}
	h.GDNVGrouped, _ = r.GetMetadataBool("prism.hadamard.gdn_v_grouped")
	return h, nil
}
