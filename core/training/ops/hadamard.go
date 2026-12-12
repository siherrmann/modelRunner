package ops

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Hadamard modes (bit flags), identical to gpuer's hadamard_transform_kernel.
const (
	HadamardSignsBefore uint32 = 1 // multiply by Signs before the transform
	HadamardSignsAfter  uint32 = 2 // multiply by Signs after the transform
)

// Hadamard is the activation rotation of Hadamard-folded checkpoints (Prism ternary
// Bonsai). Every block of Block consecutive columns of a row is multiplied by the
// normalised Walsh-Hadamard matrix H (Sylvester order, H = H^T, H H = I):
//
//	y[blk] = s_a .* ( H ( s_b .* x[perm(blk)] ) ),   s_b = Signs if Mode&Before, s_a = Signs if Mode&After
//
// Before a folded projection the model needs H(s .* x) (Mode = Before); the token
// embedding, stored in the rotated basis, is rotated back with Mode = After.
//
// Perm packs the delta-net "grouped value head" gather: hd | nk<<12 | rep<<22. When
// non-zero, source column k is read from k%hd + hd*((k/hd)/rep + nk*((k/hd)%rep)).
// Zero means identity. The op is orthogonal, so Backward is the transpose:
// un-sign, transform (H is its own transpose), un-sign, scatter through perm^-1.
type Hadamard struct {
	Name  string
	Block int
	Mode  uint32
	Signs []float32 // len == row width; may be nil when Mode == 0
	Perm  uint32

	signsT *tensor.T // device copy of Signs, built on first use
}

func (h *Hadamard) Kind() string     { return "hadamard" }
func (h *Hadamard) Params() []*Param { return nil }

func (h *Hadamard) permOf() (hd, nk, rep int, on bool) {
	hd, nk, rep = int(h.Perm&0xFFF), int((h.Perm>>12)&0x3FF), int((h.Perm>>22)&0x3FF)
	return hd, nk, rep, h.Perm != 0 && hd > 0 && nk > 0 && rep > 1
}

func (h *Hadamard) src(k int) int {
	hd, nk, rep, on := h.permOf()
	if !on {
		return k
	}
	r2 := k / hd
	return k%hd + hd*(r2/rep+nk*(r2%rep))
}

func wht(buf []float32) {
	n := len(buf)
	for step := 1; step < n; step <<= 1 {
		for i := 0; i < n; i += step << 1 {
			for j := i; j < i+step; j++ {
				a, b := buf[j], buf[j+step]
				buf[j], buf[j+step] = a+b, a-b
			}
		}
	}
}

func (h *Hadamard) check(width int) {
	if h.Block <= 0 || h.Block&(h.Block-1) != 0 || width%h.Block != 0 {
		panic(fmt.Sprintf("hadamard %q: width %d is not a multiple of the power-of-two block %d", h.Name, width, h.Block))
	}
	if h.Mode&3 != 0 && len(h.Signs) < width {
		panic(fmt.Sprintf("hadamard %q: %d signs for width %d", h.Name, len(h.Signs), width))
	}
}

func (h *Hadamard) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	w := x.Cols()
	h.check(w)
	rows := x.Rows()
	y := tensor.New(x.Shape...)
	scale := float32(1 / math.Sqrt(float64(h.Block)))
	nb := w / h.Block
	parallelFor(rows*nb, func(lo, hi int) {
		buf := make([]float32, h.Block)
		for item := lo; item < hi; item++ {
			r, b := item/nb, item%nb
			for i := 0; i < h.Block; i++ {
				k := b*h.Block + i
				v := x.Data[r*w+h.src(k)]
				if h.Mode&HadamardSignsBefore != 0 {
					v *= h.Signs[k]
				}
				buf[i] = v
			}
			wht(buf)
			for i := 0; i < h.Block; i++ {
				k := b*h.Block + i
				v := buf[i] * scale
				if h.Mode&HadamardSignsAfter != 0 {
					v *= h.Signs[k]
				}
				y.Data[r*w+k] = v
			}
		}
	})
	return y, nil
}

func (h *Hadamard) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	if !bc.Need(0) {
		return []*tensor.T{nil}
	}
	w := dy.Cols()
	h.check(w)
	rows := dy.Rows()
	dx := tensor.New(dy.Shape...)
	scale := float32(1 / math.Sqrt(float64(h.Block)))
	nb := w / h.Block
	parallelFor(rows*nb, func(lo, hi int) {
		buf := make([]float32, h.Block)
		for item := lo; item < hi; item++ {
			r, b := item/nb, item%nb
			for i := 0; i < h.Block; i++ {
				k := b*h.Block + i
				v := dy.Data[r*w+k]
				if h.Mode&HadamardSignsAfter != 0 {
					v *= h.Signs[k]
				}
				buf[i] = v
			}
			wht(buf)
			for i := 0; i < h.Block; i++ {
				k := b*h.Block + i
				v := buf[i] * scale
				if h.Mode&HadamardSignsBefore != 0 {
					v *= h.Signs[k]
				}
				dx.Data[r*w+h.src(k)] = v
			}
		}
	})
	return []*tensor.T{dx}
}
