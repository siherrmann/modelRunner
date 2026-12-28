package autograd_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/require"
)

// fakeDev is a device whose memory is a Go slice per tensor (tensor.T.Dev). It knows every buffer in use, so a test can see leaks, and
// reading a released buffer panics. Kernels do not exist on it: only onDevice ops run there.
type fakeDev struct {
	ops.Dev
	live map[*tensor.T]bool
	adds int
}

func newFakeDev() *fakeDev { return &fakeDev{live: map[*tensor.T]bool{}} }

// put stores data as a new transient device tensor.
func (d *fakeDev) put(data []float32, shape ...int) *tensor.T {
	t := &tensor.T{Shape: shape, Dev: append([]float32(nil), data...), Home: d, HostStale: true, Transient: true}
	d.live[t] = true
	return t
}

// read returns the values of t, uploading a host tensor on first use like a real device session.
func (d *fakeDev) read(t *tensor.T) []float32 {
	if t.Dev == nil {
		if t.HostStale {
			panic("fakeDev: read of a released tensor")
		}
		t.Dev, t.Home = append([]float32(nil), t.Data...), d
		d.live[t] = true
	}
	return t.Dev.([]float32)
}

func (d *fakeDev) ToHost(t *tensor.T) error {
	if t.Dev == nil {
		panic("fakeDev: download of a released tensor")
	}
	t.Data = append([]float32(nil), t.Dev.([]float32)...)
	return nil
}

func (d *fakeDev) Release(t *tensor.T) {
	delete(d.live, t)
	t.Dev = nil
}

func (d *fakeDev) ZeroDev(t *tensor.T) { clear(t.Dev.([]float32)) }

func (d *fakeDev) Add(a, b *tensor.T) *tensor.T {
	d.adds++
	x, y := d.read(a), d.read(b)
	s := make([]float32, len(x))
	for i := range s {
		s[i] = x[i] + y[i]
	}
	return d.put(s, a.Shape...)
}

// transient counts the buffers in use that belong to a run (parameters and graph inputs stay on the device on purpose).
func (d *fakeDev) transient() int {
	n := 0
	for t := range d.live {
		if t.Transient {
			n++
		}
	}
	return n
}

// onHost hides the device implementation of an op.
type onHost struct{ ops.Op }

// onDevice runs a host op on the fakeDev: inputs are read from device memory, outputs and gradients live there.
type onDevice struct{ ops.Op }

// devSaved is the host op's saved state plus a device buffer the run has to release.
type devSaved struct {
	host any
	buf  *tensor.T
}

func (s devSaved) Release() { s.buf.Free() }

func (o onDevice) ForwardDev(d ops.Dev, in []*tensor.T) (*tensor.T, any) {
	fd := d.(*fakeDev)
	host := fd.hosts(in)
	out, saved := o.Forward(host)
	return fd.put(out.Data, out.Shape...), devSaved{saved, fd.put([]float32{1}, 1)}
}

func (o onDevice) BackwardDev(d ops.Dev, bc *ops.BackCtx, dOut *tensor.T) []*tensor.T {
	fd := d.(*fakeDev)
	sv := bc.Saved.(devSaved)
	fd.read(sv.buf) // must still be there
	dy := fd.hosts([]*tensor.T{dOut})[0]
	grads := o.Backward(&ops.BackCtx{In: fd.hosts(bc.In), Out: fd.hosts([]*tensor.T{bc.Out})[0], Saved: sv.host, NeedIn: bc.NeedIn}, dy)
	for i, g := range grads {
		switch g {
		case nil:
		case dy:
			grads[i] = dOut // handed on unchanged (Add)
		default:
			grads[i] = fd.put(g.Data, g.Shape...)
		}
	}
	return grads
}

// hosts returns host copies of device tensors.
func (d *fakeDev) hosts(in []*tensor.T) []*tensor.T {
	out := make([]*tensor.T, len(in))
	for i, t := range in {
		out[i] = tensor.FromData(append([]float32(nil), d.read(t)...), t.Shape...)
	}
	return out
}

// param returns a named parameter with the given values.
func param(name string, trainable bool, data []float32, shape ...int) *ops.Param {
	return &ops.Param{Name: name, W: tensor.FromData(data, shape...), Trainable: trainable}
}

// requirePanic asserts that f panics with a message containing want.
func requirePanic(t *testing.T, want string, f func()) {
	t.Helper()
	defer func() {
		t.Helper()
		msg, _ := recover().(string)
		require.Contains(t, msg, want)
	}()
	f()
}
