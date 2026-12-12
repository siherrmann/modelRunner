package ops

import (
	"math"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// RoPEStyle names how rotary pairs are laid out inside a head. It is an
// explicit flag, never an assumption: the wrong one scrambles Q/K and the
// model emits fluent but wrong text.
type RoPEStyle int

const (
	// RoPENeoX pairs element i with i+rot/2 (Gemma, Qwen2/3, GPT-NeoX).
	RoPENeoX RoPEStyle = iota
	// RoPEInterleaved pairs elements 2i and 2i+1 (original LLaMA / Mistral
	// layout; llama.cpp's "norm" rope).
	RoPEInterleaved
)

// RoPE rotates Q or K. The input is [T, NHeads*HeadDim]; the first RotaryDim
// elements of each head are rotated (RotaryDim 0 means the whole head), the rest
// pass through. Position of row t is PosOffset+t unless Positions is set.
// Backward is the inverse rotation.
type RoPE struct {
	Name      string
	NHeads    int
	HeadDim   int
	RotaryDim int
	Theta     float64
	Style     RoPEStyle
	PosOffset int
	Positions []int
}

func (r *RoPE) Kind() string     { return "rope" }
func (r *RoPE) Params() []*Param { return nil }

func (r *RoPE) rot() int {
	if r.RotaryDim <= 0 || r.RotaryDim > r.HeadDim {
		return r.HeadDim
	}
	return r.RotaryDim
}

func (r *RoPE) apply(x *tensor.T, inverse bool) *tensor.T {
	y := x.Clone()
	t := x.Rows()
	rd := r.rot()
	half := rd / 2
	// cos/sin table per (position, pair)
	inv := make([]float64, half)
	for i := range inv {
		inv[i] = math.Pow(r.Theta, -2*float64(i)/float64(rd))
	}
	parallelFor(t, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			pos := r.PosOffset + row
			if r.Positions != nil {
				pos = r.Positions[row]
			}
			for h := 0; h < r.NHeads; h++ {
				base := row*r.NHeads*r.HeadDim + h*r.HeadDim
				for i := 0; i < half; i++ {
					ang := float64(pos) * inv[i]
					c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
					if inverse {
						s = -s
					}
					var ia, ib int
					if r.Style == RoPEInterleaved {
						ia, ib = base+2*i, base+2*i+1
					} else {
						ia, ib = base+i, base+i+half
					}
					a, b := x.Data[ia], x.Data[ib]
					y.Data[ia] = a*c - b*s
					y.Data[ib] = a*s + b*c
				}
			}
		}
	})
	return y
}

func (r *RoPE) Forward(in []*tensor.T) (*tensor.T, any) { return r.apply(in[0], false), nil }

func (r *RoPE) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	if !bc.Need(0) {
		return []*tensor.T{nil}
	}
	return []*tensor.T{r.apply(dy, true)}
}
