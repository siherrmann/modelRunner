package eval

import (
	"math/rand"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

// Fabricated outcomes (a test of an evaluation rule needs known arms).
func armsWith(r *rand.Rand, n int, fullOnly, offOnly, seedFlip float64) Arms {
	a := Arms{Name: "tools"}
	for i := 0; i < n; i++ {
		u := r.Float64()
		base := r.Intn(2) == 0
		switch {
		case u < fullOnly:
			a.Full, a.LearnOff, a.AdapterOff = append(a.Full, true), append(a.LearnOff, false), append(a.AdapterOff, false)
		case u < fullOnly+offOnly:
			a.Full, a.LearnOff, a.AdapterOff = append(a.Full, false), append(a.LearnOff, true), append(a.AdapterOff, true)
		default:
			a.Full, a.LearnOff, a.AdapterOff = append(a.Full, base), append(a.LearnOff, base), append(a.AdapterOff, base)
		}
		s := a.Full[i]
		if r.Float64() < seedFlip {
			s = !s
		}
		a.Seed2 = append(a.Seed2, s)
	}
	return a
}

func TestArmsGainOnlyAgainstTheMatchingControl(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	rep := armsWith(r, 120, 0.15, 0.02, 0.03).Evaluate(ArmsOptions{MinGain: 5, MinN: 90})
	if rep.Verdict != "gain" || !rep.LearnGain {
		t.Fatalf("%s", rep)
	}
	if rep.Learning == nil || rep.Adapter == nil || rep.Noise == nil {
		t.Fatalf("a report lacks an arm: %+v", rep)
	}
	if !strings.Contains(rep.String(), "full vs learning off") {
		t.Fatalf("%s", rep)
	}
	// no gain at all: the arms are the same
	same := armsWith(r, 120, 0, 0, 0.03).Evaluate(ArmsOptions{MinGain: 5, MinN: 90})
	if same.Verdict != "no gain" {
		t.Fatalf("%s", same)
	}
	// a big gain on too few items is inconclusive, never a gain
	few := armsWith(r, 40, 0.4, 0, 0.0).Evaluate(ArmsOptions{MinGain: 5, MinN: 90})
	if few.Verdict != "inconclusive" || few.LearnGain {
		t.Fatalf("%s", few)
	}
	// without the learning-off arm nothing can be concluded
	a := armsWith(r, 120, 0.2, 0, 0)
	a.LearnOff = nil
	if v := a.Evaluate(ArmsOptions{MinGain: 5}); v.Verdict != "inconclusive" {
		t.Fatalf("%s", v)
	}
	// a gain that is smaller than the flips between two seeds is noise
	noisy := armsWith(r, 120, 0.07, 0, 0.5).Evaluate(ArmsOptions{MinGain: 5, MinN: 90})
	if noisy.Verdict == "gain" {
		t.Fatalf("a gain below the seed noise was accepted: %s", noisy)
	}
}

func TestArmsOptions_fill(t *testing.T) {
	t.Run("the defaults", func(t *testing.T) {
		o := ArmsOptions{MinGain: -3}
		o.fill()
		assert.Equal(t, ArmsOptions{MinGain: 0, Alpha: 0.05, MinN: 90}, o)
	})
	t.Run("given values stay", func(t *testing.T) {
		o := ArmsOptions{MinGain: 5, Alpha: 0.01, MinN: 10}
		o.fill()
		assert.Equal(t, ArmsOptions{MinGain: 5, Alpha: 0.01, MinN: 10}, o)
	})
}

func TestArms_Evaluate(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	t.Run("a gain beyond the control and the noise", func(t *testing.T) {
		rep := armsWith(r, 120, 0.15, 0.02, 0.03).Evaluate(ArmsOptions{MinGain: 5, MinN: 90})
		assert.Equal(t, "gain", rep.Verdict)
		assert.True(t, rep.LearnGain)
	})
	t.Run("no learning-off arm", func(t *testing.T) {
		rep := Arms{Full: []bool{true}}.Evaluate(ArmsOptions{})
		assert.Equal(t, "inconclusive", rep.Verdict)
		assert.Contains(t, rep.Reasons[0], "no learning-off control arm")
	})
	t.Run("too few items", func(t *testing.T) {
		rep := Arms{Full: []bool{true}, LearnOff: []bool{false}}.Evaluate(ArmsOptions{MinN: 5})
		assert.Equal(t, "inconclusive", rep.Verdict)
		assert.Contains(t, rep.Reasons[0], "1 items < minimum 5")
	})
	t.Run("no gain", func(t *testing.T) {
		rep := armsWith(r, 120, 0.0, 0.1, 0).Evaluate(ArmsOptions{MinGain: 5, MinN: 90})
		assert.Equal(t, "no gain", rep.Verdict)
	})
	t.Run("the gain is within the seed noise", func(t *testing.T) {
		rep := armsWith(r, 120, 0.1, 0.0, 0.5).Evaluate(ArmsOptions{MinGain: 1, MinN: 90})
		assert.Equal(t, "inconclusive", rep.Verdict)
		assert.Contains(t, rep.Reasons[0], "seed noise")
	})
}

func TestArmsReport_String(t *testing.T) {
	t.Run("every part of the report", func(t *testing.T) {
		rep := armsWith(rand.New(rand.NewSource(1)), 120, 0.15, 0.02, 0.03).Evaluate(ArmsOptions{MinGain: 5, MinN: 90})
		s := rep.String()
		assert.True(t, strings.HasPrefix(s, "tools (n=120): gain\n"))
		assert.Contains(t, s, "seed noise: ")
		assert.Contains(t, s, "  - ")
	})
	t.Run("only the verdict", func(t *testing.T) {
		assert.Equal(t, "x (n=0): inconclusive\n", ArmsReport{Name: "x", Verdict: "inconclusive"}.String())
	})
}
