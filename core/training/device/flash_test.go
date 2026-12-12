package device_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// flashTol: the fused kernels multiply fp16 operands (10 mantissa bits) with fp32 accumulation; forward and gradients agree with the fp32 host
// op to ~1e-3 relative (3e-3 for sharp softmaxes with large logits), the chunked-GEMM path to 1e-5.
const flashTol = 5e-3

// TestFlashAttention runs the fused attention (forward and backward) against the host op over tile-edge shapes (T not a multiple of the 16-row /
// 64-key steps), GQA group sizes, every supported head size, windows, packed segments, sinks, softcap, bidirectional masks and sharp logits, and
// then the same cases on the chunked path (SetFlash(false)) so that the fallback stays tested.
func TestFlashAttention(t *testing.T) {
	s := session(t)
	if !s.FlashSupported(128) {
		t.Skip("platform without the fused attention kernels")
	}
	defer s.SetFlash(true)
	type fc struct {
		name                string
		nh, nkv, hd, window int
		T                   int
		cap, scale          float32
		bidir, sinks        bool
		seg                 []int32
		qstd                float64
	}
	cases := []fc{
		{"t17_mha64", 4, 4, 64, 0, 17, 0, 0, false, false, nil, 1},
		{"t63_gqa_hd128", 8, 2, 128, 0, 63, 0, 0, false, false, nil, 1},
		{"t65_hd256", 4, 2, 256, 0, 65, 0, 0, false, false, nil, 1},
		{"t130_hd512_group4", 8, 2, 512, 0, 130, 0, 1, false, false, nil, 1},
		{"window2", 4, 2, 64, 2, 100, 0, 0, false, false, nil, 1},
		{"window_gt_T", 4, 2, 128, 500, 100, 0, 0, false, false, nil, 1},
		{"window33_hd256", 8, 2, 256, 33, 150, 0, 1, false, false, nil, 1},
		{"softcap_sharp", 4, 2, 128, 0, 200, 20, 0, false, false, nil, 3},
		{"bidir_softcap", 4, 1, 64, 0, 77, 30, 0, true, false, nil, 1},
		{"sinks_window_flint", 8, 2, 128, 33, 300, 0, 0, false, true, nil, 1},
		{"segments_odd_boundaries", 4, 2, 128, 0, 200, 0, 0, false, true, []int32{0, 37, 111, 150}, 1},
		{"segments_window_hd256", 8, 2, 256, 40, 260, 0, 1, false, false, []int32{0, 17, 200}, 1},
		{"sharp_hd64", 4, 2, 64, 0, 300, 0, 0.25, false, false, nil, 2},
		{"mid_3000_window", 4, 2, 128, 700, 2600, 0, 0, false, true, nil, 1},
	}
	// head sizes between the buckets (SigLIP's 72, 96, 160, and 320 in the column-split h512 bucket) where the platform runs them
	for _, c := range []fc{
		{"t50_hd72", 4, 2, 72, 0, 50, 0, 0, false, false, nil, 1},
		{"t70_hd96_window", 4, 2, 96, 20, 70, 0, 0, false, true, nil, 1},
		{"t65_hd160_softcap", 4, 1, 160, 0, 65, 30, 0, false, false, nil, 1},
		{"t40_hd320_segments", 4, 2, 320, 0, 40, 0, 0, false, false, []int32{0, 13}, 1},
	} {
		if s.FlashSupported(c.hd) {
			cases = append(cases, c)
		}
	}
	for _, flash := range []bool{true, false} {
		for _, c := range cases {
			c := c
			t.Run(fmt.Sprintf("flash=%v/%s", flash, c.name), func(t *testing.T) {
				s.SetFlash(flash)
				mk := func() ops.Op {
					a := &ops.Attention{NHeads: c.nh, NKV: c.nkv, HeadDim: c.hd, Window: c.window, Softcap: c.cap, Scale: c.scale, Bidirectional: c.bidir}
					if c.sinks {
						rng := rand.New(rand.NewSource(77))
						a.Sinks = make([]float32, c.nh)
						for i := range a.Sinks {
							a.Sinks[i] = float32(rng.NormFloat64())
						}
					}
					return a
				}
				gen := func(rng *rand.Rand) []*tensor.T {
					in := []*tensor.T{gradcheck.Randn(rng, c.qstd, c.T, c.nh*c.hd), gradcheck.Randn(rng, c.qstd, c.T, c.nkv*c.hd), gradcheck.Randn(rng, 1, c.T, c.nkv*c.hd)}
					if c.seg != nil {
						seg := make([]int32, c.T)
						cur := int32(0)
						for i := range seg {
							for _, st := range c.seg {
								if int32(i) >= st {
									cur = st
								}
							}
							seg[i] = cur
						}
						in = append(in, tensor.Ids(seg))
					}
					return in
				}
				tol := flashTol
				if !flash {
					tol = attentionTol
				}
				runBoth(t, s, opCase{name: c.name, mk: mk, in: gen, tol: tol})
			})
		}
	}
}
