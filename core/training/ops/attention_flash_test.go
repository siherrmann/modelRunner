package ops

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeFlash is a device with fused attention kernels that run the host attention from nothing but the arguments of the call. It counts the
// buffers in use.
type fakeFlash struct {
	Dev
	noFwd, noBwd bool
	live         int
	segEnd       []float32
}

func (f *fakeFlash) FlashSupported(int) bool    { return !f.noFwd }
func (f *fakeFlash) FlashBwdSupported(int) bool { return !f.noBwd }

func (f *fakeFlash) Alloc(shape ...int) *tensor.T {
	t := tensor.New(shape...)
	t.Home, t.Dev, t.Transient = f, true, true
	f.live++
	return t
}

func (f *fakeFlash) ToHost(*tensor.T) error { return nil }
func (f *fakeFlash) ZeroDev(*tensor.T)      {}
func (f *fakeFlash) Release(t *tensor.T)    { f.live--; t.Dev = nil }

// host is the attention and its inputs that the arguments describe.
func (f *fakeFlash) host(a FlashArgs) (*Attention, []*tensor.T) {
	h := &Attention{NHeads: a.NH, NKV: a.NKV, HeadDim: a.HD, Window: a.Window, Bidirectional: a.Bidirectional, Scale: a.Scale, Softcap: a.Softcap}
	if a.Sinks != nil {
		h.Sinks = a.Sinks.Data
	}
	in := []*tensor.T{a.Q, a.K, a.V}
	if a.Seg != nil {
		ids := make([]int32, a.T)
		for i := range ids {
			ids[i] = int32(a.Seg.Data[i])
		}
		in = append(in, tensor.Ids(ids))
	}
	return h, in
}

func (f *fakeFlash) FlashFwd(a FlashArgs) error {
	h, in := f.host(a)
	o, _ := h.Forward(in)
	copy(a.O.Data, o.Data)
	return nil
}

func (f *fakeFlash) FlashBwd(a FlashBwdArgs) error {
	h, in := f.host(a.FlashArgs)
	g := h.Backward(&BackCtx{In: in, Out: a.O, NeedIn: []bool{true, true, true}}, a.DO)
	copy(a.DQ.Data, g[0].Data)
	copy(a.DK.Data, g[1].Data)
	copy(a.DV.Data, g[2].Data)
	if a.SegEnd != nil {
		f.segEnd = a.SegEnd.Data
	}
	return nil
}

func randTensor(rng *rand.Rand, shape ...int) *tensor.T {
	t := tensor.New(shape...)
	for i := range t.Data {
		t.Data[i] = float32(rng.NormFloat64())
	}
	return t
}

func TestAttention_flashDev(t *testing.T) {
	a := &Attention{NHeads: 4, NKV: 2, HeadDim: 4}
	t.Run("takes a device with both kernels", func(t *testing.T) {
		for _, bwd := range []bool{false, true} {
			_, ok := a.flashDev(&fakeFlash{}, bwd)
			assert.True(t, ok)
		}
	})
	t.Run("needs the kernel of the direction", func(t *testing.T) {
		_, ok := a.flashDev(&fakeFlash{noFwd: true}, false)
		assert.False(t, ok)
		_, ok = a.flashDev(&fakeFlash{noBwd: true}, false)
		assert.True(t, ok)
		_, ok = a.flashDev(&fakeFlash{noBwd: true}, true)
		assert.False(t, ok)
	})
	t.Run("a device without fused kernels is refused", func(t *testing.T) {
		_, ok := a.flashDev(struct{ Dev }{}, false)
		assert.False(t, ok)
	})
	t.Run("heads that do not group are refused", func(t *testing.T) {
		_, ok := (&Attention{NHeads: 3, NKV: 2, HeadDim: 4}).flashDev(&fakeFlash{}, false)
		assert.False(t, ok)
	})
}

func TestAttention_backwardFlash(t *testing.T) {
	const T, hd = 6, 4
	segs := []int32{0, 0, 2, 2, 2, 5}
	for name, a := range map[string]*Attention{
		"plain":                    {NHeads: 4, NKV: 2, HeadDim: hd},
		"window, softcap, scale":   {NHeads: 4, NKV: 2, HeadDim: hd, Window: 2, Softcap: 3, Scale: 0.8},
		"bidirectional with sinks": {NHeads: 4, NKV: 2, HeadDim: hd, Bidirectional: true, Sinks: []float32{0.5, -1, 2, 0}},
	} {
		for _, packed := range []bool{false, true} {
			t.Run(name+map[bool]string{false: "", true: " over segments"}[packed]+" hands everything to the device that the host result needs", func(t *testing.T) {
				rng := rand.New(rand.NewSource(1))
				in := []*tensor.T{randTensor(rng, T, 4*hd), randTensor(rng, T, 2*hd), randTensor(rng, T, 2*hd)}
				if packed {
					in = append(in, tensor.Ids(segs))
				}
				dO := randTensor(rng, T, 4*hd)
				want, _ := a.Forward(in)
				wantG := a.Backward(&BackCtx{In: in, Out: want, NeedIn: []bool{true, true, true}}, dO)

				d := &fakeFlash{}
				op, ok := AsDevOp(a)
				require.True(t, ok)
				got, saved := op.ForwardDev(d, in)
				assert.Equal(t, want.Data, got.Data)
				g := op.BackwardDev(d, &BackCtx{In: in, Out: got, Saved: saved, NeedIn: []bool{true, true, true}}, dO)
				require.Len(t, g, len(in))
				for i := 0; i < 3; i++ {
					assert.Equal(t, wantG[i].Data, g[i].Data)
					g[i].Free()
				}
				if packed {
					assert.Nil(t, g[3])
					assert.Equal(t, []float32{2, 2, 5, 5, 5, 6}, d.segEnd)
				}
				got.Free()
				saved.(Releaser).Release()
				assert.Zero(t, d.live, "device buffers left")
			})
		}
	}
}

func Test_segEndTensor(t *testing.T) {
	for name, c := range map[string]struct {
		seg  []int32
		want []float32
	}{
		"one segment ends at the last row":      {[]int32{0, 0, 0}, []float32{3, 3, 3}},
		"every row ends where its segment does": {[]int32{0, 1, 1, 3}, []float32{1, 3, 3, 4}},
	} {
		t.Run(name, func(t *testing.T) {
			x := segEndTensor(c.seg, len(c.seg))
			assert.Equal(t, c.want, x.Data)
			assert.True(t, x.Transient)
		})
	}
}
