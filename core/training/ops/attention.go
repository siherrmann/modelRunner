package ops

import (
	"math"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Attention is scaled dot-product attention over a full sequence with
// grouped-query heads. Inputs are q [T, NHeads*HeadDim], k and v
// [T, NKV*HeadDim]; the output is [T, NHeads*HeadDim].
//
// Every architectural variant is an explicit field with a documented default:
//
//	Scale    0 means 1/sqrt(HeadDim). Gemma models that fold the scale into
//	         QK-norm set 1.
//	Window   0 means full causal attention; >0 limits row i to the last
//	         Window positions (sliding-window layers).
//	Softcap  0 means none; >0 applies cap*tanh(s/cap) to the scores
//	         (Gemma-2 style).
//	Bidirectional  true drops the causal mask (encoders, prefix-LM).
//
// Backward recomputes each softmax row from q and k instead of saving the
// T x T probability matrix: memory stays O(T) per head at the price of one
// extra score pass. Workers split by KV head, so the dK/dV accumulation of the
// query heads that share a KV head never races.
type Attention struct {
	Name          string
	NHeads, NKV   int
	HeadDim       int
	Scale         float32
	Window        int
	Softcap       float32
	Bidirectional bool
	// Sinks, when set (len NHeads), adds one learned logit per query head to the softmax denominator -- an attention sink that takes
	// probability mass but has no value (Recursive Flint, gpt-oss). nil = no sink. The sinks are frozen here (not Params).
	Sinks []float32

	// seg is the per-row segment start of the current call (a packed batch of independent examples: a row sees only its own segment); it is
	// set from the optional fourth input and nil for a single sequence.
	seg []int32

	sinkT *tensor.T // device copy of Sinks, built on first use
}

func (a *Attention) Kind() string     { return "attention" }
func (a *Attention) Params() []*Param { return nil }

func (a *Attention) scale() float32 {
	if a.Scale != 0 {
		return a.Scale
	}
	return float32(1 / math.Sqrt(float64(a.HeadDim)))
}

// span returns the key range [lo,hi) visible to query row i.
func (a *Attention) span(i, t int) (int, int) {
	lo, hi := 0, i+1
	if a.Bidirectional {
		hi = t
	}
	if a.Window > 0 && !a.Bidirectional {
		if l := i - a.Window + 1; l > lo {
			lo = l
		}
	}
	if a.seg != nil && !a.Bidirectional {
		if s := int(a.seg[i]); s > lo {
			lo = s
		}
	}
	return lo, hi
}

// probRow fills p[lo:hi] with the softmax probabilities of query row i for
// head qh; sc receives the post-cap pre-softmax scores (needed for the cap
// derivative). Returns lo, hi.
func (a *Attention) probRow(q, k []float32, t, i, qh, kvh int, p, sc []float32) (int, int) {
	hd := a.HeadDim
	qw, kw := a.NHeads*hd, a.NKV*hd
	lo, hi := a.span(i, t)
	qv := q[i*qw+qh*hd : i*qw+(qh+1)*hd]
	scale := a.scale()
	mx := float32(math.Inf(-1))
	for j := lo; j < hi; j++ {
		s := dot(qv, k[j*kw+kvh*hd:j*kw+(kvh+1)*hd]) * scale
		if a.Softcap > 0 {
			s = a.Softcap * float32(math.Tanh(float64(s/a.Softcap)))
		}
		sc[j] = s
		if s > mx {
			mx = s
		}
	}
	var sum float64
	if len(a.Sinks) > 0 {
		if a.Sinks[qh] > mx {
			mx = a.Sinks[qh]
		}
		sum = math.Exp(float64(a.Sinks[qh] - mx))
	}
	for j := lo; j < hi; j++ {
		e := math.Exp(float64(sc[j] - mx))
		p[j] = float32(e)
		sum += e
	}
	inv := float32(1 / sum)
	for j := lo; j < hi; j++ {
		p[j] *= inv
	}
	return lo, hi
}

func (a *Attention) Forward(in []*tensor.T) (*tensor.T, any) {
	q, k, v := in[0], in[1], in[2]
	a.seg = segOf(in)
	t := q.Rows()
	hd := a.HeadDim
	qw, kw := a.NHeads*hd, a.NKV*hd
	group := a.NHeads / a.NKV
	out := tensor.New(t, qw)
	parallelFor(a.NKV, func(lo, hi int) {
		p := make([]float32, t)
		sc := make([]float32, t)
		for kvh := lo; kvh < hi; kvh++ {
			for g := 0; g < group; g++ {
				qh := kvh*group + g
				for i := 0; i < t; i++ {
					l, h := a.probRow(q.Data, k.Data, t, i, qh, kvh, p, sc)
					o := out.Data[i*qw+qh*hd : i*qw+(qh+1)*hd]
					for j := l; j < h; j++ {
						axpy(p[j], v.Data[j*kw+kvh*hd:j*kw+(kvh+1)*hd], o)
					}
				}
			}
		}
	})
	return out, nil
}

func (a *Attention) Backward(bc *BackCtx, dOut *tensor.T) []*tensor.T {
	q, k, v := bc.In[0], bc.In[1], bc.In[2]
	a.seg = segOf(bc.In)
	t := q.Rows()
	hd := a.HeadDim
	qw, kw := a.NHeads*hd, a.NKV*hd
	group := a.NHeads / a.NKV
	scale := a.scale()
	dq, dk, dv := tensor.New(t, qw), tensor.New(t, kw), tensor.New(t, kw)
	parallelFor(a.NKV, func(lo, hi int) {
		p := make([]float32, t)
		sc := make([]float32, t)
		dp := make([]float32, t)
		for kvh := lo; kvh < hi; kvh++ {
			for g := 0; g < group; g++ {
				qh := kvh*group + g
				for i := 0; i < t; i++ {
					l, h := a.probRow(q.Data, k.Data, t, i, qh, kvh, p, sc)
					do := dOut.Data[i*qw+qh*hd : i*qw+(qh+1)*hd]
					var sumPdP float32
					for j := l; j < h; j++ {
						vj := v.Data[j*kw+kvh*hd : j*kw+(kvh+1)*hd]
						dp[j] = dot(do, vj)
						sumPdP += p[j] * dp[j]
						axpy(p[j], do, dv.Data[j*kw+kvh*hd:j*kw+(kvh+1)*hd])
					}
					qv := q.Data[i*qw+qh*hd : i*qw+(qh+1)*hd]
					dqv := dq.Data[i*qw+qh*hd : i*qw+(qh+1)*hd]
					for j := l; j < h; j++ {
						ds := p[j] * (dp[j] - sumPdP)
						if a.Softcap > 0 {
							r := sc[j] / a.Softcap
							ds *= 1 - r*r
						}
						ds *= scale
						axpy(ds, k.Data[j*kw+kvh*hd:j*kw+(kvh+1)*hd], dqv)
						axpy(ds, qv, dk.Data[j*kw+kvh*hd:j*kw+(kvh+1)*hd])
					}
				}
			}
		}
	})
	if len(bc.In) > 3 {
		return []*tensor.T{dq, dk, dv, nil}
	}
	return []*tensor.T{dq, dk, dv}
}

// segOf returns the optional segment-start input (an id tensor of one start index per row), nil when absent.
func segOf(in []*tensor.T) []int32 {
	if len(in) > 3 && in[3] != nil && len(in[3].IDs) > 0 {
		return in[3].IDs
	}
	return nil
}
