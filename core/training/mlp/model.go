package mlp

import (
	"math"
	"math/rand"

	"github.com/siherrmann/modelrunner/model"
)

// MLP is a trained (or freshly initialized) network on the host. W[l] is [in, out] row-major.
type MLP struct {
	Spec model.TabularSpec
	W    [][]float32
	B    [][]float32
	Mean []float32 // feature standardization, applied before the first layer
	Std  []float32
	Meta map[string]string
}

// NewMLP initializes weights (He for ReLU-like activations, Xavier otherwise) with the given seed.
func NewMLP(spec model.TabularSpec, seed int64) (*MLP, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	m := &MLP{Spec: spec, Meta: map[string]string{}}
	d := spec.Dims()
	for l := 0; l+1 < len(d); l++ {
		in, out := d[l], d[l+1]
		scale := math.Sqrt(2.0 / float64(in+out))
		if spec.Act == model.TABULAR_ACT_RELU || spec.Act == model.TABULAR_ACT_SILU || spec.Act == model.TABULAR_ACT_GELU || spec.Act == model.TABULAR_ACT_GELU_TANH {
			scale = math.Sqrt(2.0 / float64(in))
		}
		w := make([]float32, in*out)
		for i := range w {
			w[i] = float32(rng.NormFloat64() * scale)
		}
		m.W = append(m.W, w)
		m.B = append(m.B, make([]float32, out))
	}
	m.Mean = make([]float32, spec.Inputs)
	m.Std = make([]float32, spec.Inputs)
	for i := range m.Std {
		m.Std[i] = 1
	}
	return m, nil
}

// FitStandardization sets Mean/Std from the finite values of rows (constant features get Std 1).
func (m *MLP) FitStandardization(x [][]float32) {
	if len(x) == 0 {
		return
	}
	for j := 0; j < m.Spec.Inputs; j++ {
		var s, ss, n float64
		for _, r := range x {
			if v := float64(r[j]); finite(v) {
				s += v
				n++
			}
		}
		mean := s / max(n, 1)
		for _, r := range x {
			if v := float64(r[j]); finite(v) {
				ss += (v - mean) * (v - mean)
			}
		}
		sd := math.Sqrt(ss / max(n, 1))
		if sd < 1e-12 {
			sd = 1
		}
		m.Mean[j], m.Std[j] = float32(mean), float32(sd)
	}
}

// Standardize writes the standardized rows into dst (rows*Inputs). Non-finite inputs become 0
// (the feature mean), so one broken feature can not produce a NaN prediction.
func (m *MLP) Standardize(x [][]float32, dst []float32) {
	in := m.Spec.Inputs
	for i, r := range x {
		for j := 0; j < in; j++ {
			v := (r[j] - m.Mean[j]) / m.Std[j]
			if !finite(float64(v)) {
				v = 0
			}
			dst[i*in+j] = v
		}
	}
}

// finite reports whether v is neither NaN nor an infinity.
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// Params returns the total number of trainable parameters.
func (m *MLP) Params() int {
	n := 0
	for l := range m.W {
		n += len(m.W[l]) + len(m.B[l])
	}
	return n
}

// Clone returns a deep copy.
func (m *MLP) Clone() *MLP {
	c := &MLP{Spec: m.Spec, Mean: append([]float32(nil), m.Mean...), Std: append([]float32(nil), m.Std...), Meta: map[string]string{}}
	c.Spec.Hidden = append([]int(nil), m.Spec.Hidden...)
	for l := range m.W {
		c.W = append(c.W, append([]float32(nil), m.W[l]...))
		c.B = append(c.B, append([]float32(nil), m.B[l]...))
	}
	for k, v := range m.Meta {
		c.Meta[k] = v
	}
	return c
}

// OutputTransform maps raw outputs (logits) to predictions in place: sigmoid for binary,
// softmax per row for multiclass, identity for regression.
func OutputTransform(task model.TabularTask, out []float32, outputs int) {
	switch task {
	case model.TABULAR_BINARY:
		for i, z := range out {
			out[i] = float32(1 / (1 + math.Exp(-float64(z))))
		}
	case model.TABULAR_MULTICLASS:
		for r := 0; r+outputs <= len(out); r += outputs {
			row := out[r : r+outputs]
			mx := row[0]
			for _, z := range row {
				if z > mx {
					mx = z
				}
			}
			var s float64
			for i, z := range row {
				e := math.Exp(float64(z - mx))
				row[i] = float32(e)
				s += e
			}
			for i := range row {
				row[i] = float32(float64(row[i]) / s)
			}
		}
	}
}
