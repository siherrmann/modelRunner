package eval

import (
	"fmt"
	"strings"

	"github.com/siherrmann/gpuer/core/learn/gate"
)

// arms.go (W6, P5b / plan 11.5): the mandatory control arms of every measurement of learning, evaluated paired on the SAME items. A gain only counts
// against the matching control arm:
//
//	Full        learning on, adapter on (the system under test)
//	LearnOff    learning off, the same history in the context (NoLearn): what the run gains from merely having seen the usage in its context
//	AdapterOff  the adapter off, learning on: what the adapter adds
//	Seed2       a second seed of the Full arm: how many outcomes flip by chance (the floor under every difference)
//
// The statistics are gpuer/core/learn/gate (exact sign test on the discordant items, Wilson intervals); this file only arranges the arms. W7 wires the arms
// into the one evaluation frame: every item list is the per-item outcome of one task set, so the arms of a run line up index by index.

// Arms holds the per-item outcomes (true = solved) of one task set under the four arms. A nil arm is "not run".
type Arms struct {
	Name                              string
	Full, LearnOff, AdapterOff, Seed2 []bool
}

// ArmsOptions are the acceptance thresholds.
type ArmsOptions struct {
	MinGain int     // items the full arm must solve more than a control arm (R3: 5)
	Alpha   float64 // one-sided level of the sign test (0.05)
	MinN    int     // items below which nothing is concluded (R5: 100; R3 with the 90 tool tasks: 90)
}

func (o *ArmsOptions) fill() {
	if o.Alpha <= 0 {
		o.Alpha = 0.05
	}
	if o.MinN <= 0 {
		o.MinN = 90
	}
	if o.MinGain < 0 {
		o.MinGain = 0
	}
}

// ArmsReport is the evaluation of one Arms.
type ArmsReport struct {
	Name      string
	N         int
	Learning  *gate.Contrast // Full vs LearnOff
	Adapter   *gate.Contrast // Full vs AdapterOff
	Noise     *gate.Noise    // Full vs Seed2
	Verdict   string         // "gain" | "no gain" | "inconclusive"
	Reasons   []string
	LearnGain bool // the learning arm beats the history control beyond noise
}

// Evaluate pairs the arms. The learning gain is established only if the full arm beats the learning-off arm by at least MinGain items with p < Alpha AND
// by more than the flips between two seeds of the same arm (when a second seed was run); with fewer than MinN items, or without the learning-off arm, the
// verdict is "inconclusive" -- never a gain.
func (a Arms) Evaluate(o ArmsOptions) ArmsReport {
	o.fill()
	r := ArmsReport{Name: a.Name, N: len(a.Full)}
	if a.LearnOff != nil {
		c := gate.Compare(gate.Arm{Name: "full", Out: a.Full}, gate.Arm{Name: "learning off", Out: a.LearnOff}, o.MinGain, o.Alpha)
		r.Learning = &c
	}
	if a.AdapterOff != nil {
		c := gate.Compare(gate.Arm{Name: "full", Out: a.Full}, gate.Arm{Name: "adapter off", Out: a.AdapterOff}, o.MinGain, o.Alpha)
		r.Adapter = &c
	}
	if a.Seed2 != nil {
		n := gate.SeedNoise(a.Full, a.Seed2)
		r.Noise = &n
	}
	switch {
	case r.Learning == nil:
		r.Verdict, r.Reasons = "inconclusive", []string{"no learning-off control arm was run: a gain over the context history cannot be shown"}
	case r.N < o.MinN:
		r.Verdict, r.Reasons = "inconclusive", []string{fmt.Sprintf("%d items < minimum %d", r.N, o.MinN)}
	case !r.Learning.Pass:
		r.Verdict, r.Reasons = "no gain", []string{"no gain beyond the learning-off control: " + r.Learning.String()}
	case r.Noise != nil && r.Learning.Gain <= r.Noise.Flips/2:
		r.Verdict, r.Reasons = "inconclusive", []string{fmt.Sprintf("the gain (%+d items) does not exceed the seed noise (%d of %d outcomes flip between two seeds)", r.Learning.Gain, r.Noise.Flips, r.Noise.N)}
	default:
		r.Verdict, r.LearnGain = "gain", true
		r.Reasons = []string{r.Learning.String()}
	}
	return r
}

// String renders the report.
func (r ArmsReport) String() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "%s (n=%d): %s\n", r.Name, r.N, r.Verdict)
	if r.Learning != nil {
		fmt.Fprintf(&sb, "  %s\n", r.Learning)
	}
	if r.Adapter != nil {
		fmt.Fprintf(&sb, "  %s\n", r.Adapter)
	}
	if r.Noise != nil {
		fmt.Fprintf(&sb, "  seed noise: %d of %d outcomes flip (%.0f%%, CI %.0f-%.0f%%), seed A solved %+d items more than seed B\n", r.Noise.Flips, r.Noise.N,
			100*r.Noise.FlipRate, 100*r.Noise.Lo, 100*r.Noise.Hi, r.Noise.Net)
	}
	for _, x := range r.Reasons {
		fmt.Fprintf(&sb, "  - %s\n", x)
	}
	return sb.String()
}
