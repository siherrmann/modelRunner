package ops

import (
	"math"

	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// HeadLoss is the language-model head fused with the loss:
//
//	loss = sum_i w_i * ( logsumexp(z_i) - z_i[target_i] ),  z = softcap(hidden . W^T)
//
// The logits are never materialized for the whole sequence. At vocab 262k and
// 512 tokens they would be 537 MB; instead rows are processed in chunks of
// Chunk, and backward recomputes each chunk's logits. Rows whose weight is 0
// (prompt tokens, padding) are skipped entirely, which for chat-format SFT
// removes most of the head's cost.
//
// Inputs: hidden [T,H] and a targets tensor whose IDs are the target token ids
// and whose Data are the per-token weights. The output is the scalar sum
// (shape [1]); dividing by the token count is the trainer's job, so gradient
// accumulation across several sequences stays exact.
type HeadLoss struct {
	Name    string
	W       Weight
	Softcap float32
	Chunk   int

	// Filled by Forward, read by eval code. Not safe for concurrent use of one op.
	LastWeight  float64 // sum of weights (the divisor for a mean)
	LastCorrect float64 // weight of positions whose argmax equals the target
}

func (h *HeadLoss) Kind() string { return "headloss" }

func (h *HeadLoss) Params() []*Param {
	if gw, ok := h.W.(GradWeight); ok {
		return []*Param{gw.Param()}
	}
	return nil
}

func (h *HeadLoss) chunk() int {
	if h.Chunk > 0 {
		return h.Chunk
	}
	return 64
}

// active returns the rows with a non-zero weight.
func activeRows(tg *tensor.T) []int {
	var rows []int
	for i, w := range tg.Data {
		if w != 0 {
			rows = append(rows, i)
		}
	}
	return rows
}

// logits computes the (capped) logits for rows[lo:hi] into dst [(hi-lo), V].
func (h *HeadLoss) logits(hidden *tensor.T, rows []int, dst []float32) {
	d := hidden.Cols()
	buf := make([]float32, len(rows)*d)
	for i, r := range rows {
		copy(buf[i*d:(i+1)*d], hidden.Data[r*d:(r+1)*d])
	}
	h.W.MulT(buf, len(rows), dst)
	if h.Softcap > 0 {
		for i, v := range dst[:len(rows)*h.W.Out()] {
			dst[i] = h.Softcap * float32(math.Tanh(float64(v/h.Softcap)))
		}
	}
}

func (h *HeadLoss) Forward(in []*tensor.T) (*tensor.T, any) {
	hidden, tg := in[0], in[1]
	rows := activeRows(tg)
	v := h.W.Out()
	var total, wsum, correct float64
	ch := h.chunk()
	z := make([]float32, ch*v)
	for lo := 0; lo < len(rows); lo += ch {
		hi := lo + ch
		if hi > len(rows) {
			hi = len(rows)
		}
		h.logits(hidden, rows[lo:hi], z)
		for i, r := range rows[lo:hi] {
			zr := z[i*v : (i+1)*v]
			mx, arg := zr[0], 0
			for j, x := range zr {
				if x > mx {
					mx, arg = x, j
				}
			}
			var sum float64
			for _, x := range zr {
				sum += math.Exp(float64(x - mx))
			}
			lse := float64(mx) + math.Log(sum)
			w := float64(tg.Data[r])
			total += w * (lse - float64(zr[tg.IDs[r]]))
			wsum += w
			if arg == int(tg.IDs[r]) {
				correct += w
			}
		}
	}
	h.LastWeight, h.LastCorrect = wsum, correct
	out := tensor.New(1)
	out.Data[0] = float32(total)
	return out, nil
}

func (h *HeadLoss) Backward(bc *BackCtx, dOut *tensor.T) []*tensor.T {
	hidden, tg := bc.In[0], bc.In[1]
	rows := activeRows(tg)
	v := h.W.Out()
	d := hidden.Cols()
	seed := dOut.Data[0]
	dh := tensor.New(hidden.Shape...)
	ch := h.chunk()
	z := make([]float32, ch*v)
	buf := make([]float32, ch*d)
	for lo := 0; lo < len(rows); lo += ch {
		hi := lo + ch
		if hi > len(rows) {
			hi = len(rows)
		}
		h.logits(hidden, rows[lo:hi], z)
		for i, r := range rows[lo:hi] {
			zr := z[i*v : (i+1)*v]
			mx := zr[0]
			for _, x := range zr {
				if x > mx {
					mx = x
				}
			}
			var sum float64
			for _, x := range zr {
				sum += math.Exp(float64(x - mx))
			}
			w := tg.Data[r] * seed
			for j, x := range zr {
				p := float32(math.Exp(float64(x-mx)) / sum)
				if j == int(tg.IDs[r]) {
					p -= 1
				}
				g := w * p
				if h.Softcap > 0 {
					c := x / h.Softcap
					g *= 1 - c*c
				}
				zr[j] = g
			}
		}
		n := hi - lo
		h.W.MulBack(z[:n*v], n, buf[:n*d])
		for i, r := range rows[lo:hi] {
			copy(dh.Data[r*d:(r+1)*d], buf[i*d:(i+1)*d])
		}
		if gw, ok := h.W.(GradWeight); ok && gw.Param().Trainable {
			// dW += dz^T . hidden_rows
			hb := make([]float32, n*d)
			for i, r := range rows[lo:hi] {
				copy(hb[i*d:(i+1)*d], hidden.Data[r*d:(r+1)*d])
			}
			GemmTN(gw.Param().EnsureGrad().Data, z[:n*v], hb, v, d, n, true)
		}
	}
	return []*tensor.T{dh, nil}
}
