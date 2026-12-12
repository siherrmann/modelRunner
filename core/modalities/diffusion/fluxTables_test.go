package diffusion

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	ggraph "github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

func TestFluxRopeTables(t *testing.T) {
	axes := []int{4, 6, 6}
	const heads, txtN, gridH, gridW = 2, 3, 2, 3
	const n = txtN + gridH*gridW
	half := (4 + 6 + 6) / 2
	cos, sin, err := FluxRopeTables(heads, axes, 10000, txtN, gridH, gridW)
	require.NoError(t, err)
	require.Len(t, cos, heads*n*half)
	require.Len(t, sin, heads*n*half)
	at := func(tab []float32, h, tok, p int) float64 { return float64(tab[(h*n+tok)*half+p]) }

	t.Run("text tokens have position zero on every axis: no rotation", func(t *testing.T) {
		for tok := 0; tok < txtN; tok++ {
			for p := 0; p < half; p++ {
				assert.Equal(t, 1.0, at(cos, 0, tok, p))
				assert.Equal(t, 0.0, at(sin, 0, tok, p))
			}
		}
	})

	t.Run("the first axis (frame) never rotates image tokens either", func(t *testing.T) {
		for tok := txtN; tok < n; tok++ {
			for p := 0; p < axes[0]/2; p++ {
				assert.Equal(t, 1.0, at(cos, 0, tok, p))
				assert.Equal(t, 0.0, at(sin, 0, tok, p))
			}
		}
	})

	t.Run("the row axis rotates by the row id and the column axis by the column id", func(t *testing.T) {
		// image token (row 1, col 2) is token txtN + 1*gridW + 2
		tok := txtN + 1*gridW + 2
		for j := 0; j < axes[1]/2; j++ {
			omega := 1 / math.Pow(10000, float64(2*j)/float64(axes[1]))
			p := axes[0]/2 + j
			assert.InDelta(t, math.Cos(1*omega), at(cos, 0, tok, p), 1e-6, "row axis pair %d", j)
			assert.InDelta(t, math.Sin(1*omega), at(sin, 0, tok, p), 1e-6)
			q := axes[0]/2 + axes[1]/2 + j
			assert.InDelta(t, math.Cos(2*omega), at(cos, 0, tok, q), 1e-6, "column axis pair %d", j)
			assert.InDelta(t, math.Sin(2*omega), at(sin, 0, tok, q), 1e-6)
		}
	})

	t.Run("the tables are the same for every head", func(t *testing.T) {
		for tok := 0; tok < n; tok++ {
			for p := 0; p < half; p++ {
				assert.Equal(t, at(cos, 0, tok, p), at(cos, 1, tok, p))
				assert.Equal(t, at(sin, 0, tok, p), at(sin, 1, tok, p))
			}
		}
	})

	t.Run("rotating with the tables on the device equals the float64 reference rotation", func(t *testing.T) {
		scenarioFluxRope_MatchesReference(t)
	})

	t.Run("invalid arguments are rejected", func(t *testing.T) {
		_, _, err := FluxRopeTables(0, axes, 10000, txtN, gridH, gridW)
		assert.ErrorContains(t, err, "heads")
		_, _, err = FluxRopeTables(heads, axes, 10000, txtN, 0, gridW)
		assert.ErrorContains(t, err, "grid")
		_, _, err = FluxRopeTables(heads, axes, 1, txtN, gridH, gridW)
		assert.ErrorContains(t, err, "theta")
		_, _, err = FluxRopeTables(heads, []int{4, 6}, 10000, txtN, gridH, gridW)
		assert.ErrorContains(t, err, "3")
		_, _, err = FluxRopeTables(heads, []int{4, 5, 6}, 10000, txtN, gridH, gridW)
		assert.ErrorContains(t, err, "odd")
	})
}

// scenarioFluxRope_MatchesReference rotates random queries with the graph ApplyRope and
// the FluxRopeTables tables and compares the result with the float64 rotation of the
// reference (which pairs the features and rotates them one by one from the position ids).
func scenarioFluxRope_MatchesReference(t *testing.T) {
	env := newGraphTestEnv(t)
	axes := []int{4, 6, 6}
	const heads, hd, txtN, gridH, gridW = 2, 16, 3, 2, 3
	const n = txtN + gridH*gridW
	rng := rand.New(rand.NewSource(3))
	x := gaussVals(rng, n*heads*hd, 1, 0)
	cos, sin, err := FluxRopeTables(heads, axes, 10000, txtN, gridH, gridW)
	require.NoError(t, err)

	got := runGraph(t, env, func(g *graphs.Builder) ([]stagedInput, ggraph.TensorID) {
		xi := g.P.Pinned("x", n*heads*hd)
		ci := g.P.Pinned("cos", len(cos))
		si := g.P.Pinned("sin", len(sin))
		out := g.ApplyRope("rope", xi, ci, si, heads, n, hd)
		return []stagedInput{{xi, x}, {ci, cos}, {si, sin}}, out
	}, n*heads*hd)

	rot := refRope(f64s(x), n, heads, hd, refFluxIDs(txtN, gridH, gridW), axes, 10000)
	// the graph returns [head, token, (even outputs, odd outputs)]
	want := make([]float64, len(rot))
	for tok := 0; tok < n; tok++ {
		for h := 0; h < heads; h++ {
			for p := 0; p < hd/2; p++ {
				want[(h*n+tok)*hd+p] = rot[(tok*heads+h)*hd+2*p]
				want[(h*n+tok)*hd+hd/2+p] = rot[(tok*heads+h)*hd+2*p+1]
			}
		}
	}
	relClose(t, want, got, 5e-3, "rope")
}

func TestFluxTimestepEmbeddingInto(t *testing.T) {
	env := newCPUEnv(t)
	embed := func(t *testing.T, ts float64, dim int) []float32 {
		t.Helper()
		pos := env.up(t, []float32{float32(ts)})
		out := env.up(t, make([]float32, dim))
		require.NoError(t, FluxTimestepEmbeddingInto(env.ctx.DriverContext(), env.g.Engine, out, pos, dim))
		return env.down(t, out, dim)
	}

	t.Run("t = 0 is cos 1 then sin 0", func(t *testing.T) {
		assert.Equal(t, []float32{1, 1, 1, 1, 0, 0, 0, 0}, embed(t, 0, 8))
	})

	t.Run("cosines come first, then sines, at geometrically spaced frequencies", func(t *testing.T) {
		const dim = 16
		const ts = 800.0
		e := embed(t, ts, dim)
		require.Len(t, e, dim)
		for i := 0; i < dim/2; i++ {
			f := math.Pow(10000, -float64(i)/float64(dim/2))
			assert.InDelta(t, math.Cos(ts*f), float64(e[i]), 1e-6, "cos %d", i)
			assert.InDelta(t, math.Sin(ts*f), float64(e[dim/2+i]), 1e-6, "sin %d", i)
		}
	})

	t.Run("the first frequency is 1", func(t *testing.T) {
		e := embed(t, 1, 256)
		assert.InDelta(t, math.Cos(1), float64(e[0]), 1e-6)
		assert.InDelta(t, math.Sin(1), float64(e[128]), 1e-6)
	})

	t.Run("an odd dimension is rejected", func(t *testing.T) {
		pos := env.up(t, []float32{1})
		assert.Error(t, FluxTimestepEmbeddingInto(env.ctx.DriverContext(), env.g.Engine, pos, pos, 3))
	})
}

func TestFluxShiftMu(t *testing.T) {
	c := FluxSchedulerConfig{BaseSeqLen: 256, MaxSeqLen: 4096, BaseShift: 0.5, MaxShift: 1.15}
	assert.InDelta(t, 0.5, FluxShiftMu(c, 256), 1e-12, "the base length gets the base shift")
	assert.InDelta(t, 1.15, FluxShiftMu(c, 4096), 1e-12, "the maximum length gets the maximum shift")
	assert.InDelta(t, 0.825, FluxShiftMu(c, 2176), 1e-12, "in between it is linear")
}

func TestFluxSigmas(t *testing.T) {
	schnell := FluxSchedulerConfig{NumTrainTimesteps: 1000, Shift: 1, BaseSeqLen: 256, MaxSeqLen: 4096, BaseShift: 0.5, MaxShift: 1.15}

	t.Run("schnell: 4 steps are 1, 0.75, 0.5, 0.25 and the terminal 0 (static shift 1, no dynamic shifting)", func(t *testing.T) {
		got, err := FluxSigmas(schnell, 4, 1024)
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float64{1, 0.75, 0.5, 0.25, 0}, got, 1e-12)
	})

	t.Run("one step goes from 1 to 0", func(t *testing.T) {
		got, err := FluxSigmas(schnell, 1, 1024)
		require.NoError(t, err)
		assert.Equal(t, []float64{1, 0}, got)
	})

	t.Run("a static shift bends the schedule towards high noise: s' = shift s / (1 + (shift-1) s)", func(t *testing.T) {
		c := schnell
		c.Shift = 3
		got, err := FluxSigmas(c, 4, 1024)
		require.NoError(t, err)
		want := []float64{1, 3 * 0.75 / (1 + 2*0.75), 3 * 0.5 / (1 + 2*0.5), 3 * 0.25 / (1 + 2*0.25), 0}
		assert.InDeltaSlice(t, want, got, 1e-12)
	})

	t.Run("dynamic shifting uses mu of the image sequence length: s' = e^mu / (e^mu + (1/s - 1))", func(t *testing.T) {
		c := schnell
		c.UseDynamicShifting = true
		got, err := FluxSigmas(c, 4, 4096)
		require.NoError(t, err)
		e := math.Exp(1.15)
		want := []float64{1, e / (e + 1/0.75 - 1), e / (e + 1/0.5 - 1), e / (e + 1/0.25 - 1), 0}
		assert.InDeltaSlice(t, want, got, 1e-12)
		for i := 1; i < len(got); i++ {
			assert.Less(t, got[i], got[i-1], "strictly decreasing")
		}
	})

	t.Run("the schedule always starts at 1 and ends at 0", func(t *testing.T) {
		for _, steps := range []int{2, 5, 28} {
			got, err := FluxSigmas(schnell, steps, 4096)
			require.NoError(t, err)
			require.Len(t, got, steps+1)
			assert.Equal(t, 1.0, got[0])
			assert.Equal(t, 0.0, got[steps])
		}
	})

	t.Run("invalid arguments are rejected", func(t *testing.T) {
		_, err := FluxSigmas(schnell, 0, 1024)
		assert.ErrorContains(t, err, "steps")
		c := schnell
		c.UseDynamicShifting = true
		c.MaxSeqLen = c.BaseSeqLen
		_, err = FluxSigmas(c, 4, 1024)
		assert.ErrorContains(t, err, "max_image_seq_len")
	})
}

// fluxRopeTablesHost is the float64 host implementation FluxRopeTablesDevice replaced; it is the oracle of the device tables.
func fluxRopeTablesHost(heads int, axesDims []int, theta float64, txtN, gridH, gridW int) (cos, sin []float32, err error) {
	if heads <= 0 || txtN < 0 || gridH <= 0 || gridW <= 0 || theta <= 1 {
		return nil, nil, fmt.Errorf("flux rope: %d heads, %d text tokens, %dx%d grid, theta %g", heads, txtN, gridH, gridW, theta)
	}
	if len(axesDims) != 3 {
		return nil, nil, fmt.Errorf("flux rope: %d rotary axes, want 3 (frame, row, column)", len(axesDims))
	}
	half := 0
	for i, d := range axesDims {
		if d <= 0 || d%2 != 0 {
			return nil, nil, fmt.Errorf("flux rope: axis %d has the odd or empty width %d", i, d)
		}
		half += d / 2
	}
	n := txtN + gridH*gridW
	cos = make([]float32, heads*n*half)
	sin = make([]float32, heads*n*half)
	for tok := 0; tok < n; tok++ {
		var ids [3]float64
		if tok >= txtN {
			cell := tok - txtN
			ids = [3]float64{0, float64(cell / gridW), float64(cell % gridW)}
		}
		p := 0
		for axis, d := range axesDims {
			for j := 0; j < d/2; j++ {
				omega := 1.0 / math.Pow(theta, float64(2*j)/float64(d))
				angle := ids[axis] * omega
				c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
				for h := 0; h < heads; h++ {
					cos[(h*n+tok)*half+p] = c
					sin[(h*n+tok)*half+p] = s
				}
				p++
			}
		}
	}
	return cos, sin, nil
}

// FluxRopeTables runs FluxRopeTablesDevice on the CPU platform and returns the tables on the host (the tests below inspect them).
func FluxRopeTables(heads int, axesDims []int, theta float64, txtN, gridH, gridW int) (cos, sin []float32, err error) {
	env := newCPUEnvNoT()
	defer env.close()
	dCos, dSin, err := FluxRopeTablesDevice(backend.DriverContext{Driver: env.g.Driver}, env.g.Engine, heads, axesDims, theta, txtN, gridH, gridW)
	if err != nil {
		return nil, nil, err
	}
	n := txtN + gridH*gridW
	half := 0
	for _, d := range axesDims {
		half += d / 2
	}
	read := func(p backend.DevicePtr) []float32 {
		b := make([]byte, heads*n*half*4)
		_ = env.g.Driver.MemcpyD2H(b, p)
		return core.BytesToFloat32(b)
	}
	cos, sin = read(dCos), read(dSin)
	env.g.Driver.Free(dCos)
	env.g.Driver.Free(dSin)
	return cos, sin, nil
}

type cpuEnvNoT struct{ g *gpuer.Gpuer }

func newCPUEnvNoT() *cpuEnvNoT {
	g, err := gpuer.New(gpuer.PLATFORM_CPU)
	if err != nil {
		panic(err)
	}
	return &cpuEnvNoT{g: g}
}

func (e *cpuEnvNoT) close() { e.g.Close() }

// The device tables equal the float64 host tables to float32 rounding.
func TestFluxRopeTablesDeviceMatchesHost(t *testing.T) {
	axes := []int{16, 56, 56}
	const heads, txtN, gridH, gridW = 3, 5, 4, 6
	gotCos, gotSin, err := FluxRopeTables(heads, axes, 10000, txtN, gridH, gridW)
	require.NoError(t, err)
	wantCos, wantSin, err := fluxRopeTablesHost(heads, axes, 10000, txtN, gridH, gridW)
	require.NoError(t, err)
	require.Len(t, gotCos, len(wantCos))
	var worst float64
	for i := range wantCos {
		worst = math.Max(worst, math.Abs(float64(gotCos[i]-wantCos[i])))
		worst = math.Max(worst, math.Abs(float64(gotSin[i]-wantSin[i])))
	}
	assert.Less(t, worst, 1e-6)
}
