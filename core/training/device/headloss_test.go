package device_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// TestDevHeadLossPinned runs the fused head loss on a head big enough (>= 64 MB as bf16) for the device to pin a bf16 copy and multiply
// against it (PinBF16, split-K dh product), and compares loss, correct-weight and the hidden-state gradient with the host op.
func TestDevHeadLossPinned(t *testing.T) {
	s := session(t)
	const V, H, T = 16384, 2048, 300
	rng := rand.New(rand.NewSource(21))
	wm := gradcheck.Randn(rng, 0.03, V, H)
	hostW := ops.NewDense(&ops.Param{Name: "head", W: wm.Clone()})
	devW, err := s.UploadDense(ops.NewDense(&ops.Param{Name: "head", W: wm.Clone()}))
	if err != nil {
		t.Fatal(err)
	}
	for _, cap := range []float32{0, 30} {
		hidden := gradcheck.Randn(rng, 1, T, H)
		tg := tensor.New(T)
		tg.IDs = make([]int32, T)
		for i := range tg.IDs {
			tg.IDs[i] = int32(rng.Intn(V))
			if i%3 != 0 {
				tg.Data[i] = float32(0.5 + rng.Float64())
			}
		}
		host := &ops.HeadLoss{Name: "h", W: hostW, Softcap: cap}
		dev := &ops.HeadLoss{Name: "h", W: devW, Softcap: cap}
		hh, ht := hidden.Clone(), tg.Clone()
		ht.IDs = tg.IDs
		hout, _ := host.Forward([]*tensor.T{hh, ht})
		dd, dt := hidden.Clone(), tg.Clone()
		dt.IDs = tg.IDs
		dd.Transient, dt.Transient = true, true
		dop, _ := ops.AsDevOp(dev)
		pins := s.Pins()
		dout, _ := dop.ForwardDev(s, []*tensor.T{dd, dt})
		if got, want := float64(dout.Host()[0]), float64(hout.Data[0]); math.Abs(got-want) > 2e-3*math.Abs(want) {
			t.Errorf("cap %v: loss %v, host %v", cap, got, want)
		}
		if math.Abs(dev.LastCorrect-host.LastCorrect) > 0.05*host.LastWeight+1e-6 {
			t.Errorf("cap %v: correct weight %v, host %v", cap, dev.LastCorrect, host.LastCorrect)
		}
		one := tensor.New(1)
		one.Data[0] = 1
		hg := host.Backward(&ops.BackCtx{In: []*tensor.T{hh, ht}, Out: hout, NeedIn: []bool{true, false}}, one.Clone())
		dg := dop.BackwardDev(s, &ops.BackCtx{In: []*tensor.T{dd, dt}, Out: dout, NeedIn: []bool{true, false}}, one.Clone())
		if e := torchtest.RelRMS(dg[0].Host(), hg[0].Data); e > 2e-2 {
			t.Errorf("cap %v: dh rel-RMS %.2e", cap, e)
		}
		if s.Pins() != pins+2 { // the copy is only pinned when the card has room for it (see PinBF16)
			t.Logf("cap %v: bf16 copy pinned %d times, want 2 (forward and backward)", cap, s.Pins()-pins)
		}
	}
}
