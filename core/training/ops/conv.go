package ops

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// CausalConv1D is the depthwise causal convolution in front of a DeltaNet layer:
//
//	pre[t,c] = sum_{k<K} W[c,k] * x[t-(K-1)+k, c]      (zero left padding: training starts from an empty history)
//	y[t,c]   = silu(pre[t,c])                          when Act is ActSiLU, pre otherwise
//
// W has the GGUF layout of ssm_conv1d.weight: [C, K] with the kernel index fastest.
// Input and output are [T, C]. Frozen in LoRA training, but trainable if the Param is.
type CausalConv1D struct {
	Name   string
	C, K   int
	Weight *Param
	Act    ActKind // ActSiLU for Qwen3.5; "" for a plain convolution
}

func (c *CausalConv1D) Kind() string     { return "causal_conv1d" }
func (c *CausalConv1D) Params() []*Param { return []*Param{c.Weight} }

func (c *CausalConv1D) pre(x *tensor.T, t, ch int) float32 {
	var s float32
	for k := 0; k < c.K; k++ {
		tt := t - (c.K - 1) + k
		if tt >= 0 {
			s += c.Weight.W.Data[ch*c.K+k] * x.Data[tt*c.C+ch]
		}
	}
	return s
}

func (c *CausalConv1D) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	if x.Cols() != c.C {
		panic(fmt.Sprintf("conv1d %q: input width %d, want %d", c.Name, x.Cols(), c.C))
	}
	T := x.Rows()
	y := tensor.New(T, c.C)
	parallelFor(T, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			for ch := 0; ch < c.C; ch++ {
				p := c.pre(x, t, ch)
				if c.Act != "" {
					p = actFwd(c.Act, p)
				}
				y.Data[t*c.C+ch] = p
			}
		}
	})
	return y, nil
}

func (c *CausalConv1D) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	T := x.Rows()
	var dx *tensor.T
	if bc.Need(0) {
		dx = tensor.New(T, c.C)
	}
	trainW := c.Weight.Trainable
	var gw []float32
	if trainW {
		gw = c.Weight.EnsureGrad().Data
	}
	// parallel over channels: each channel owns its column of dx and its row of dW
	parallelFor(c.C, func(lo, hi int) {
		for ch := lo; ch < hi; ch++ {
			for t := 0; t < T; t++ {
				d := dy.Data[t*c.C+ch]
				if c.Act != "" {
					d *= actGrad(c.Act, c.pre(x, t, ch))
				}
				for k := 0; k < c.K; k++ {
					tt := t - (c.K - 1) + k
					if tt < 0 {
						continue
					}
					if dx != nil {
						dx.Data[tt*c.C+ch] += d * c.Weight.W.Data[ch*c.K+k]
					}
					if trainW {
						gw[ch*c.K+k] += d * x.Data[tt*c.C+ch]
					}
				}
			}
		}
	})
	return []*tensor.T{dx}
}

// HeadSlice copies a contiguous Len-wide window out of every Stride-wide head:
//
//	y[t, h*Len + j] = x[t, h*Stride + Offset + j]
//
// Qwen3.5's full-attention layers project [query, gate] per head into one
// [T, NHeads*2*HeadDim] tensor; two HeadSlices (Offset 0 and HeadDim) split it.
type HeadSlice struct {
	Name                        string
	NHeads, Stride, Offset, Len int
}

func (h *HeadSlice) Kind() string     { return "head_slice" }
func (h *HeadSlice) Params() []*Param { return nil }

func (h *HeadSlice) Forward(in []*tensor.T) (*tensor.T, any) {
	x := in[0]
	T := x.Rows()
	y := tensor.New(T, h.NHeads*h.Len)
	for t := 0; t < T; t++ {
		for hd := 0; hd < h.NHeads; hd++ {
			copy(y.Data[t*h.NHeads*h.Len+hd*h.Len:], x.Data[t*h.NHeads*h.Stride+hd*h.Stride+h.Offset:t*h.NHeads*h.Stride+hd*h.Stride+h.Offset+h.Len])
		}
	}
	return y, nil
}

func (h *HeadSlice) Backward(bc *BackCtx, dy *tensor.T) []*tensor.T {
	x := bc.In[0]
	T := x.Rows()
	dx := tensor.New(x.Shape...)
	for t := 0; t < T; t++ {
		for hd := 0; hd < h.NHeads; hd++ {
			copy(dx.Data[t*h.NHeads*h.Stride+hd*h.Stride+h.Offset:], dy.Data[t*h.NHeads*h.Len+hd*h.Len:t*h.NHeads*h.Len+(hd+1)*h.Len])
		}
	}
	return []*tensor.T{dx}
}
