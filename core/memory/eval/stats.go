package eval

import (
	"sort"

	"github.com/siherrmann/gpuer/core/stats"
)

// stats.go: the statistics of the frame. Nothing is implemented here: Wilson intervals, the paired comparison and the exact sign test are gpuer/core/stats; the
// learning contrasts are gpuer/core/learn/gate. These wrappers fix the confidence level (95 %) and the two descriptive helpers whose definition the reports
// quote (median = the upper middle element, percentile = index rule), so that old and new tables agree.

// Conf is the confidence level of every interval of the frame.
const Conf = 0.95

// Wilson returns the Wilson interval of k successes in n trials (n = 0: [0, 1]).
func Wilson(k, n int) (lo, hi float64) {
	if n == 0 {
		return 0, 1
	}
	return stats.Wilson(k, n, Conf)
}

// Paired compares outcome vectors of the same items: a is the variant, b the reference.
func Paired(a, b []bool) stats.PairedBool { return stats.PairedProportion(a, b, Conf) }

// Median of xs (the upper middle element; xs is not modified).
func Median(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	c := append([]float64(nil), xs...)
	sort.Float64s(c)
	return c[len(c)/2]
}

// Percentile p in [0,1] of xs by the index rule.
func Percentile(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	c := append([]float64(nil), xs...)
	sort.Float64s(c)
	return c[int(p*float64(len(c)-1))]
}

// Rate is a proportion metric with its Wilson interval.
func Rate(name string, k, n int) Metric {
	m := Metric{Name: name, N: n, Unit: "rate"}
	if n > 0 {
		m.Value = float64(k) / float64(n)
	}
	m.Lo, m.Hi = Wilson(k, n)
	return m
}

// Seeds returns n consecutive seeds starting at first (the explicit seed list of a suite run).
func Seeds(first int64, n int) []int64 {
	out := make([]int64, n)
	for i := range out {
		out[i] = first + int64(i)
	}
	return out
}
