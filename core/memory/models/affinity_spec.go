package models

import (
	"errors"

	"github.com/siherrmann/gpuer/core/graph/affinity"
)

// Affinity channels of the unit graph (memory V2, W3.3; design 3B.2/4.2). A(u,v) = sum_k w_k * x_k(u,v) over four non-negative channel values.
// gpuer/core/graph/affinity knows channels only as indices and names; the meaning of the four lives here:
//
//	seq  sequence adjacency: consecutive units of one source
//	sim  embedding similarity: cos(Cent_u, Cent_v) above MinSim, KNN neighbours per new unit
//	ref  co-reference: shared rare tokens, idf weighted (PostCap postings scanned per rare token)
//	use  co-activation: units retrieved together AND grounded (outcome log); written by the worker only, hand weight 0 until learned

// Channel indices (the order of AffinitySpec.Names and of the weights).
const (
	AffSeq = iota
	AffSim
	AffRef
	AffUse
	AffChannels
)

// ErrAffinitySpec is returned by AffinitySpec.Validate.
var ErrAffinitySpec = errors.New("models: invalid affinity spec")

// AffinitySpec fixes the channels, the hand weights (the prior of the learned combiner), the edge cap and the linking constants. The default is
// today's emergent configuration (DefaultConfig: WSeq 1, WSim 0.6, WRef 0.5, MaxDeg 32, KNN 4, MinSim 0.25, RareDF 6, PostCap 8).
type AffinitySpec struct {
	Names   []string  // channel names, index = channel id
	Hand    []float64 // hand weights = prior of the combiner
	MaxDeg  int       // neighbours kept per node
	KNN     int       // similarity neighbours linked per new unit
	MinSim  float32   // minimal cosine of a similarity edge
	RareDF  int       // a token is rare while it occurs in <= RareDF units
	PostCap int       // postings scanned per rare token
	L2      float64   // combiner regularisation towards Hand
	LR      float64   // combiner learning rate (Adagrad base step)
}

// DefaultAffinity returns the hand-weight specification. L2 0.3 / LR 0.05 are the calibrated combiner defaults (baseline/W3b-report.md).
func DefaultAffinity() AffinitySpec {
	return AffinitySpec{
		Names:   []string{"seq", "sim", "ref", "use"},
		Hand:    []float64{1, 0.6, 0.5, 0},
		MaxDeg:  32,
		KNN:     4,
		MinSim:  0.25,
		RareDF:  6,
		PostCap: 8,
		L2:      0.3,
		LR:      0.05,
	}
}

// Validate checks the shape of the spec.
func (a AffinitySpec) Validate() error {
	if len(a.Names) != AffChannels || len(a.Hand) != AffChannels || a.MaxDeg < 1 || a.KNN < 0 || a.RareDF < 1 || a.PostCap < 1 || a.L2 < 0 || a.LR <= 0 {
		return ErrAffinitySpec
	}
	for _, w := range a.Hand {
		if w < 0 {
			return ErrAffinitySpec
		}
	}
	return nil
}

// HandWeights returns the hand weights as versioned affinity weights (version 0).
func (a AffinitySpec) HandWeights() affinity.Weights {
	return affinity.Weights{Names: append([]string(nil), a.Names...), W: append([]float64(nil), a.Hand...)}
}

// NewGraph creates the copy-on-write affinity graph with the hand weights. KeepZero is set because the use channel has hand weight 0 and must
// still record its values on new edges.
func (a AffinitySpec) NewGraph() *affinity.Graph {
	g := affinity.New(a.MaxDeg, a.HandWeights())
	g.KeepZero = true
	return g
}

// NewCombiner creates the online combiner with the hand weights as prior.
func (a AffinitySpec) NewCombiner() *affinity.Combiner {
	return affinity.NewCombiner(a.Names, a.Hand, a.L2)
}
