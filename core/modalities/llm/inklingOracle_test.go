package llm

import (
	"context"
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// ikTapSink keeps the head input (the final norm applied, as the decode head sees it) of every prefill row it is
// handed, by position. Test instrumentation: it reads the rows back to the host, which the inference path never does.
type ikTapSink struct {
	drv  backend.GPUDriver
	rows map[int32][]float32
}

func (s *ikTapSink) Prefill(ctx backend.DriverContext, h backend.DevicePtr, rows, d int, seq []int, pos, tok []int32) error {
	if err := s.drv.SynchronizeDevice(); err != nil {
		return err
	}
	buf := make([]float32, rows*d)
	if err := s.drv.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&buf[0])), len(buf)*4), h.Offset(0, int64(len(buf))*4)); err != nil {
		return err
	}
	for i := 0; i < rows; i++ {
		if pos[i] < 0 { // a padding row of a partial tile
			continue
		}
		s.rows[pos[i]] = append([]float32(nil), buf[i*d:(i+1)*d]...)
	}
	return nil
}

// ikTap prefills prompt with only the first `visits` layer visits (BatchedExtras.TapLayers, which batched.go turns
// into graphs.LayerLimit for inkling) and returns the head input of every position. visits == 0 taps the whole stack.
func ikTap(t *testing.T, mr *ModelRunner, prompt []int, visits int) map[int32][]float32 {
	t.Helper()
	ids := make([]int32, len(prompt))
	for i, v := range prompt {
		ids[i] = int32(v)
	}
	sink := &ikTapSink{drv: mr.Gpuer.Driver, rows: map[int32][]float32{}}
	mr.ClearPrefixCache()
	_, err := mr.GenerateBatched(context.Background(), [][]int32{ids}, text.SamplingConfig{Temperature: 0, TopP: 1}, 1, nil, nil,
		&BatchedExtras{ImageTokenID: -1, PrefillSink: sink, TapLayers: visits})
	require.NoError(t, err)
	// The last prompt token is not prefilled (it is the row the first decode step runs), so the tap covers every
	// position but that one.
	require.GreaterOrEqual(t, len(sink.rows), len(prompt)-1, "tapped positions at %d visits", visits)
	return sink.rows
}

// ikTapError is the largest absolute and relative difference between a tapped head input and the float64 reference's
// own, over every position and channel.
func ikTapError(got map[int32][]float32, want [][]float64) (maxAbs, maxRel float64, atPos, atCh int) {
	maxAbs, maxRel, atPos, atCh = 0, 0, -1, -1
	for p, row := range want {
		g := got[int32(p)]
		if g == nil {
			continue
		}
		for c, w := range row {
			d := math.Abs(float64(g[c]) - w)
			if d > maxAbs {
				maxAbs, atPos, atCh = d, p, c
			}
			if s := math.Max(math.Abs(w), 1e-3); d/s > maxRel {
				maxRel = d / s
			}
		}
	}
	return
}

// TestInklingTinyOracleErrorByVisit measures how far each backend's activations stand from the EXACT float64
// reference, visit by visit, at Inkling 2 Mini's own structure (24 layers, a 6..18 core over three passes, so 48
// layer visits). It is the measurement that makes TestInklingTinyDepthSensitivity's token disagreement readable,
// and it answers two things that a backend-against-backend diff cannot.
//
// First, the toy AMPLIFIES: the error against the reference grows by about 1.33x per visit, so the ~1e-6 an fp32
// forward starts with reaches order 1 by visit 48. The toy's weights are untrained and its Jacobian expands; that
// is a property of this checkpoint, not of a backend, and it is the whole reason no fp32 engine can be held to the
// reference's tokens at depth. Nothing about a real checkpoint follows from it.
//
// Second, the CPU backend is not an independent fp32 implementation: its inkling kernels (platform/cpu/math,
// kernels_inkling.go) accumulate the depth mix, the row clip and the position factor in float64. So CPU sitting
// ~1000x closer to the reference than Metal is BY DESIGN, and a CPU/Metal gap of that size is not by itself a
// defect. What a gap of that size cannot explain is a STEP: amplification multiplies whatever error a backend
// already carries, so it scales both backends alike.
//
// Hence the assertions: only the first visits, where no amplification has had time to act and the arithmetic of the
// kernels themselves is what shows. The rest is logged, with a marker on any single visit that multiplies the error
// by more than 8x -- which is how the one open Metal anomaly was found (see the jump at visit 7 in the log).
func TestInklingTinyOracleErrorByVisit(t *testing.T) {
	setForTest(t, &prefillTileForce, 1) // one row per tile: the tiling is not what is being measured here
	oL, oB, oS, oE, oP, oSWA := ikLayers, ikBlock, ikStart, ikEnd, ikPasses, ikSWA
	ikLayers, ikBlock, ikStart, ikEnd, ikPasses = 24, 6, 6, 18, 3
	ikSWA = make([]bool, ikLayers)
	for i := range ikSWA {
		ikSWA[i] = (i+1)%6 != 0
	}
	defer func() { ikLayers, ikBlock, ikStart, ikEnd, ikPasses, ikSWA = oL, oB, oS, oE, oP, oSWA }()

	path, model := writeTinyInklingGGUF(t, 3)
	prompt := make([]int, 12)
	for i := range prompt {
		prompt[i] = (i*7 + 3) % ikVocab
	}
	model.kvQ8 = false
	visits := ikStart + (ikEnd-ikStart)*ikPasses + (ikLayers - ikEnd)

	// The reference's head input after each visit count, and the margin its final logits leave between the best and
	// the runner-up token: a margin near the measured error is a token that fp32 may legitimately flip either way.
	want := make([][][]float64, visits+1)
	margin := make([]float64, visits+1)
	for v := 1; v <= visits; v++ {
		model.visitLimit = v
		lg := model.forward(prompt)
		want[v] = append([][]float64(nil), model.lastHidden...)
		b1, b2 := math.Inf(-1), math.Inf(-1)
		for _, x := range lg {
			if x > b1 {
				b1, b2 = x, b1
			} else if x > b2 {
				b2 = x
			}
		}
		margin[v] = b1 - b2
	}
	model.visitLimit = 0

	for _, plat := range tfSupportedPlatforms(t) {
		t.Run(fmt.Sprint(plat), func(t *testing.T) {
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 512 << 20})
			var prev, first float64
			for v := 1; v <= visits; v++ {
				abs, rel, pos, ch := ikTapError(ikTap(t, mr, prompt, v), want[v])
				jump := ""
				if prev > 0 && abs > 8*prev {
					jump = fmt.Sprintf("  <-- %.1fx the previous visit", abs/prev)
				}
				t.Logf("visit %2d: maxAbs %.3e (pos %d ch %d) maxRel %.3e  refLogitMargin %.3e%s", v, abs, pos, ch, rel, margin[v], jump)
				prev = abs
				if v == 1 {
					first = abs
				}
				// Only the first visits are asserted. By then no amplification has had time to act, so the error is
				// the arithmetic of the kernels themselves and an fp32 forward of this width stays near its 1e-7
				// epsilon; a wrong op lands orders of magnitude out. Later visits are reported, because the toy's
				// untrained weights amplify whatever they are given (see the growth factor below) and no fp32
				// backend can be held to the reference there.
				if v <= 6 {
					require.Less(t, abs, 1e-4, "%v: the head input after %d visits is not the float64 reference's", plat, v)
				}
			}
			t.Logf("%v: error grows %.2fx per visit over %d visits (%.3e -> %.3e)", plat, math.Pow(prev/first, 1/float64(visits-1)), visits, first, prev)
		})
	}
}
