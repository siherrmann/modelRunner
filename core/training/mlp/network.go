package mlp

import (
	"fmt"

	"github.com/siherrmann/modelrunner/model"
)

// Network is an MLP resident on a Device, with buffers for batches of up to MaxBatch rows.
type Network struct {
	Dev      Device
	Spec     model.TabularSpec
	MaxBatch int

	w, b, gw, gb, mw, vw, mb, vb []Tensor
	z, a, dz, da                 []Tensor // per layer: pre-activation, activation, and their gradients
	x                            Tensor   // standardized input batch
	step                         int
}

func (n *Network) alloc(size int) (Tensor, error) {
	t, err := n.Dev.Alloc(size)
	if err != nil {
		return nil, fmt.Errorf("alloc %d values on %s: %w", size, n.Dev.Name(), err)
	}
	return t, nil
}

// NewNetwork uploads the model to the device. withGrad also allocates gradients and optimizer state.
func NewNetwork(dev Device, m *MLP, maxBatch int, withGrad bool) (*Network, error) {
	if maxBatch < 1 {
		return nil, fmt.Errorf("maxBatch must be >= 1")
	}
	n := &Network{Dev: dev, Spec: m.Spec, MaxBatch: maxBatch}
	d := m.Spec.Dims()
	var err error
	if n.x, err = n.alloc(maxBatch * d[0]); err != nil {
		return nil, err
	}
	for l := 0; l+1 < len(d); l++ {
		in, out := d[l], d[l+1]
		get := func() Tensor {
			if err != nil {
				return nil
			}
			var t Tensor
			t, err = n.alloc(in * out)
			return t
		}
		getB := func(size int) Tensor {
			if err != nil {
				return nil
			}
			var t Tensor
			t, err = n.alloc(size)
			return t
		}
		n.w = append(n.w, get())
		n.b = append(n.b, getB(out))
		n.z = append(n.z, getB(maxBatch*out))
		n.a = append(n.a, getB(maxBatch*out))
		if withGrad {
			n.gw, n.mw, n.vw = append(n.gw, get()), append(n.mw, get()), append(n.vw, get())
			n.gb, n.mb, n.vb = append(n.gb, getB(out)), append(n.mb, getB(out)), append(n.vb, getB(out))
			n.dz = append(n.dz, getB(maxBatch*out))
			n.da = append(n.da, getB(maxBatch*in))
		}
		if err != nil {
			n.Close()
			return nil, err
		}
		if err = dev.Upload(n.w[l], m.W[l]); err == nil {
			err = dev.Upload(n.b[l], m.B[l])
		}
		if err != nil {
			n.Close()
			return nil, err
		}
	}
	return n, nil
}

func (n *Network) layers() int { return len(n.w) }

// Forward runs rows standardized input rows (already uploaded with SetInput) and returns the
// raw output tensor [rows, Outputs] (logits for classification).
func (n *Network) Forward(rows int) (Tensor, error) {
	if rows < 1 || rows > n.MaxBatch {
		return nil, fmt.Errorf("batch of %d rows (max %d)", rows, n.MaxBatch)
	}
	d := n.Spec.Dims()
	in := n.x
	for l := 0; l < n.layers(); l++ {
		k, out := d[l], d[l+1]
		if err := n.Dev.MatMul(in, n.w[l], n.z[l], rows, out, k, false, false); err != nil {
			return nil, err
		}
		if err := n.Dev.BiasAddRows(n.z[l], n.b[l], rows, out); err != nil {
			return nil, err
		}
		if l == n.layers()-1 {
			return n.z[l], nil
		}
		if err := n.Dev.ActFwd(n.z[l], n.a[l], rows*out, n.Spec.Act); err != nil {
			return nil, err
		}
		in = n.a[l]
	}
	return nil, fmt.Errorf("network has no layers")
}

// SetInput uploads a standardized batch (rows*Inputs values).
func (n *Network) SetInput(x []float32) error {
	if len(x) > n.MaxBatch*n.Spec.Inputs || len(x)%n.Spec.Inputs != 0 {
		return fmt.Errorf("input of %d values does not fit %d x %d", len(x), n.MaxBatch, n.Spec.Inputs)
	}
	return n.Dev.Upload(n.x, x)
}

// Backward takes dOut = dLoss/dOutput [rows, Outputs] (host values) and computes all gradients.
// Forward must have run on the same batch.
func (n *Network) Backward(dOut []float32, rows int) error {
	if n.gw == nil {
		return fmt.Errorf("network was created without gradients")
	}
	d := n.Spec.Dims()
	L := n.layers()
	if err := n.Dev.Upload(n.dz[L-1], dOut); err != nil {
		return err
	}
	for l := L - 1; l >= 0; l-- {
		in, out := d[l], d[l+1]
		prev := n.x
		if l > 0 {
			prev = n.a[l-1]
		}
		// dW[in,out] = prev^T[in,rows] * dz[rows,out]
		if err := n.Dev.MatMul(prev, n.dz[l], n.gw[l], in, out, rows, true, false); err != nil {
			return err
		}
		if err := n.Dev.ColSum(n.dz[l], n.gb[l], rows, out); err != nil {
			return err
		}
		if l == 0 {
			break
		}
		// da[rows,in] = dz[rows,out] * W^T[out,in];  dz_prev = da * act'(z_prev)
		if err := n.Dev.MatMul(n.dz[l], n.w[l], n.da[l], rows, in, out, false, true); err != nil {
			return err
		}
		if err := n.Dev.ActBwd(n.z[l-1], n.da[l], n.dz[l-1], rows*in, n.Spec.Act); err != nil {
			return err
		}
	}
	return nil
}

// Step applies one AdamW update with the gradients of the last Backward.
func (n *Network) Step(p AdamW) error {
	n.step++
	d := n.Spec.Dims()
	for l := 0; l < n.layers(); l++ {
		if err := n.Dev.AdamWStep(n.w[l], n.gw[l], n.mw[l], n.vw[l], d[l]*d[l+1], p, n.step); err != nil {
			return err
		}
		nb := p
		nb.WeightDecay = 0 // no decay on biases
		if err := n.Dev.AdamWStep(n.b[l], n.gb[l], n.mb[l], n.vb[l], d[l+1], nb, n.step); err != nil {
			return err
		}
	}
	return nil
}

// Gradients downloads the current gradients (for tests and diagnostics).
func (n *Network) Gradients() (gw, gb [][]float32, err error) {
	if n.gw == nil {
		return nil, nil, fmt.Errorf("network was created without gradients")
	}
	if err := n.Dev.Sync(); err != nil {
		return nil, nil, err
	}
	d := n.Spec.Dims()
	for l := 0; l < n.layers(); l++ {
		w, b := make([]float32, d[l]*d[l+1]), make([]float32, d[l+1])
		if err := n.Dev.Download(n.gw[l], w); err != nil {
			return nil, nil, err
		}
		if err := n.Dev.Download(n.gb[l], b); err != nil {
			return nil, nil, err
		}
		gw, gb = append(gw, w), append(gb, b)
	}
	return gw, gb, nil
}

// CopyTo downloads the weights into m (same spec).
func (n *Network) CopyTo(m *MLP) error {
	if err := n.Dev.Sync(); err != nil {
		return err
	}
	for l := 0; l < n.layers(); l++ {
		if err := n.Dev.Download(n.w[l], m.W[l]); err != nil {
			return err
		}
		if err := n.Dev.Download(n.b[l], m.B[l]); err != nil {
			return err
		}
	}
	return nil
}

// Predict runs the model on host rows (unstandardized) and returns transformed predictions
// (probabilities for binary/multiclass, values for regression), rows*Outputs.
func (n *Network) Predict(m *MLP, x [][]float32) ([]float32, error) {
	out := make([]float32, 0, len(x)*m.Spec.Outputs)
	buf := make([]float32, n.MaxBatch*m.Spec.Inputs)
	for s := 0; s < len(x); s += n.MaxBatch {
		rows := min(n.MaxBatch, len(x)-s)
		m.Standardize(x[s:s+rows], buf)
		if err := n.SetInput(buf[:rows*m.Spec.Inputs]); err != nil {
			return nil, err
		}
		o, err := n.Forward(rows)
		if err != nil {
			return nil, err
		}
		if err := n.Dev.Sync(); err != nil {
			return nil, err
		}
		res := make([]float32, rows*m.Spec.Outputs)
		if err := n.Dev.Download(o, res); err != nil {
			return nil, err
		}
		OutputTransform(m.Spec.Task, res, m.Spec.Outputs)
		out = append(out, res...)
	}
	return out, nil
}

// Close frees all device buffers (not the device).
func (n *Network) Close() {
	for _, group := range [][]Tensor{n.w, n.b, n.gw, n.gb, n.mw, n.vw, n.mb, n.vb, n.z, n.a, n.dz, n.da} {
		for _, t := range group {
			if t != nil {
				n.Dev.Free(t)
			}
		}
	}
	if n.x != nil {
		n.Dev.Free(n.x)
	}
	n.w, n.b, n.gw, n.gb, n.x = nil, nil, nil, nil, nil
}
