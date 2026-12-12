package arch

import (
	"fmt"
	"math"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/training/ops"
)

// Gemma 4 "E" models (E2B / E4B) are an ordinary sandwich-norm decoder plus
// three things the flags alone cannot say, which is what the hooks are for:
//
//   - per-layer embeddings (PLE): one extra [T, layers*pleDim] tensor built once
//     after the embedding from (a) a projection of the scaled token embedding and
//     (b) a second, huge token table, and then read one pleDim-wide slice per layer;
//   - a per-layer "highway" after the FFN: gate = gelu(inp_gate . x), mixed with the
//     layer's PLE slice, projected back, normed, added, and scaled by a per-layer
//     constant (layer_output_scale);
//   - shared KV: the last shared_kv_layers layers reuse the K/V of an earlier layer
//     of the same attention type (sliding -> first-2, global -> first-1).
//
// The numbers follow modelrunner's reference implementation (graph/blocks/highway.go,
// the ple_finish kernel): attention scale 1, unweighted value norm, plain RMSNorm,
// final softcap, GELU(tanh).
func gemma4(c formats.ModelConfig, _ *formats.Hadamard, vocab int) (Spec, error) {
	s := base(c, vocab)
	s.Act = ops.ActGELUTanh
	s.QKNorm, s.VNorm = true, true
	s.PostAttnNorm, s.PostFFNNorm = true, true
	s.RopeStyle = ops.RoPENeoX
	s.EmbedScale = Sqrt32(s.Hidden)
	s.TiedHead = true
	s.AttnScale = 1
	s.FinalSoftcap = c.FinalLogitSoftcapping

	pleDim := int(c.EmbeddingLengthPerLayerInput)
	window := or(int(c.SlidingWindow), 512)
	swaHead := or(int(c.KeyLengthSWA), s.HeadDim)
	swaRot := or(int(c.RopeDimensionCountSWA), swaHead)
	swaTheta := or(float64(c.RopeThetaSWA), 10000)
	pattern := c.SlidingWindowPattern
	if len(pattern) < s.Layers {
		return Spec{}, fmt.Errorf("arch gemma4: metadata has no sliding_window_pattern for %d layers", s.Layers)
	}
	shared := int(c.SharedKVLayers)
	firstShared := s.Layers - shared

	s.PerLayer = make([]LayerSpec, s.Layers)
	for i := range s.PerLayer {
		l := &s.PerLayer[i]
		swa := pattern[i]
		if swa {
			l.Window, l.HeadDim, l.RotaryDim, l.RopeTheta = window, swaHead, swaRot, swaTheta
		}
		if shared > 0 && i >= firstShared {
			l.ShareKV = true
			if swa {
				l.ShareKVFrom = firstShared - 2
			} else {
				l.ShareKVFrom = firstShared - 1
			}
		}
	}

	if pleDim > 0 {
		s.Hooks.AfterEmbed = func(c *Ctx, embed string) string {
			layers := c.Spec.Layers
			w, err := c.W.Matrix("per_layer_model_proj.weight", layers*pleDim, c.Spec.Hidden)
			if err != nil {
				c.fail(err)
				return embed
			}
			proj := c.B.Add(&ops.Linear{Name: "per_layer_model_proj.weight", W: w}, "ple_proj", embed)
			proj = c.B.Add(&ops.Scale{Name: "ple_proj_scale", Factor: float32(1 / math.Sqrt(float64(c.Spec.Hidden)))}, "ple_proj_scaled", proj)
			g, err := c.W.Vector("per_layer_proj_norm.weight", pleDim, 1)
			if err != nil {
				c.fail(err)
				return embed
			}
			proj = c.B.Add(&ops.RMSNorm{Name: "per_layer_proj_norm", Dim: pleDim, Eps: c.Spec.Eps, Weight: g}, "ple_proj_normed", proj)
			table, err := c.W.Rows("per_layer_token_embd.weight", c.Spec.Vocab, layers*pleDim)
			if err != nil {
				c.fail(err)
				return embed
			}
			tok := c.B.Add(&ops.Embedding{Name: "per_layer_token_embd", Table: table, Scale: float32(math.Sqrt(float64(pleDim)))}, "ple_tok", InIDs)
			sum := c.B.Add(&ops.Add{Name: "ple_sum"}, "ple_sum", proj, tok)
			c.Vals["ple"] = c.B.Add(&ops.Scale{Name: "ple", Factor: float32(1 / math.Sqrt2)}, "ple", sum)
			return embed
		}
		s.Hooks.AfterLayer = func(c *Ctx, i int, x string) string {
			gate, err := c.W.Matrix(lname(i, "inp_gate.weight"), pleDim, c.Spec.Hidden)
			if err != nil {
				c.fail(err)
				return x
			}
			g := c.B.Add(&ops.Linear{Name: lname(i, "inp_gate.weight"), W: gate}, lname(i, "inp_gate"), x)
			g = c.B.Add(&ops.Act{Name: lname(i, "ple_act"), Fn: ops.ActGELUTanh}, lname(i, "ple_act"), g)
			sl := c.B.Add(&ops.SliceCols{Name: lname(i, "ple_slice"), Start: i * pleDim, Len: pleDim}, lname(i, "ple_slice"), c.Vals["ple"])
			mix := c.B.Add(&ops.Mul{Name: lname(i, "ple_mix")}, lname(i, "ple_mix"), g, sl)
			pw, err := c.W.Matrix(lname(i, "proj.weight"), c.Spec.Hidden, pleDim)
			if err != nil {
				c.fail(err)
				return x
			}
			back := c.B.Add(&ops.Linear{Name: lname(i, "proj.weight"), W: pw}, lname(i, "proj"), mix)
			back = c.Norm(lname(i, "post_norm"), c.Spec.Hidden, back)
			x = c.B.Add(&ops.Add{Name: lname(i, "ple_res")}, lname(i, "ple_res"), x, back)
			sc, err := c.W.Vector(lname(i, "layer_output_scale.weight"), 1, 1)
			if err != nil {
				c.fail(err)
				return x
			}
			if v := sc.W.Data[0]; v != 1 {
				x = c.B.Add(&ops.Scale{Name: lname(i, "layer_output_scale"), Factor: v}, lname(i, "layer_scaled"), x)
			}
			return x
		}
	}
	return s, nil
}

func init() { Register("gemma4", gemma4) }
