package models

import (
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/core/agg"
)

// Page head (memory V2, W3.3; design 4.4). Every page of a run carries a small head of commutative monoids from gpuer/agg. A head is the
// aggregate of the units on the page; the head of a page range (a subtree of the community dendrogram) is the Merge of the heads of its
// pages, so overview questions and routing read heads, not units. The codec is fixed by a HeadSpec; the layout version byte is stored ONCE
// per head (the payload codecs carry no tag), the full agg.Spec of every field once per file (HeadSpec.Fields).

// HeadLayoutV1 is the first (and only) page head layout.
const HeadLayoutV1 uint8 = 1

// HeadBudget is the byte budget of one page head (design 4.4 / 4.5 e).
const HeadBudget = 256

// ErrHeadLayout is returned for a head whose layout byte differs from the spec.
var ErrHeadLayout = errors.New("models: page head layout version mismatch")

// HeadSpec fixes the monoids of a page head: which fields, with which parameters, in which order. The zero value is invalid; use DefaultHeadSpec.
type HeadSpec struct {
	Layout  uint8 // layout version (the first byte of an encoded head)
	Budget  int   // byte budget (HeadBudget)
	Dim     int   // centroid dimension (SumVec)
	CentF16 bool  // centroid sum stored as half floats
	NearK   int   // heaviest neighbour pages kept (TopK)
	Hist    int   // buckets of the source-kind histogram
	Words   int   // 64-bit words of the term Bloom filter
	BloomK  int   // Bloom probes
}

// DefaultHeadSpec is layout 1: 1 B version + Tokens i64 (8) + Epochs MinMax (16) + SumVec N u32 + 64 x f16 (132) + TopK-8 neighbour pages
// (id u32, weight u16, error u16: 50) + Histogram 8 x u16 (16) + Bloom 256 bit (32) = 255 B. The unit count is SumVec.N (no separate Count).
func DefaultHeadSpec() HeadSpec {
	return HeadSpec{Layout: HeadLayoutV1, Budget: HeadBudget, Dim: 64, CentF16: true, NearK: 8, Hist: 8, Words: 4, BloomK: 5}
}

// The field descriptors of a spec (pure values).
func (s HeadSpec) CentAgg() agg.SumVec   { return agg.SumVec{Dim: s.Dim, F16: s.CentF16, CountBytes: 4} }
func (s HeadSpec) NearAgg() agg.TopK     { return agg.TopK{K: s.NearK, KeyBytes: 4, CountBytes: 2} }
func (s HeadSpec) SrcAgg() agg.Histogram { return agg.Histogram{Buckets: s.Hist, Bytes: 2} }
func (s HeadSpec) TermAgg() agg.Bloom    { return agg.Bloom{Words: s.Words, K: s.BloomK} }
func (s HeadSpec) EpochAgg() agg.MinMax  { return agg.MinMax{} }
func (s HeadSpec) TokensAgg() agg.Sum    { return agg.Sum{} }

// HeadField is one stored field of a head: its name, byte width and the agg.Spec bytes that identify codec and parameters.
type HeadField struct {
	Name  string
	Width int
	Spec  []byte
}

// Fields lists the stored fields in encoding order (without the version byte).
func (s HeadSpec) Fields() []HeadField {
	return []HeadField{
		{"tokens", s.TokensAgg().Width(), s.TokensAgg().Spec()},
		{"epochs", s.EpochAgg().Width(), s.EpochAgg().Spec()},
		{"centroid", s.CentAgg().Width(), s.CentAgg().Spec()},
		{"near", s.NearAgg().Width(), s.NearAgg().Spec()},
		{"sources", s.SrcAgg().Width(), s.SrcAgg().Spec()},
		{"terms", s.TermAgg().Width(), s.TermAgg().Spec()},
	}
}

// Width is the encoded size of one head including the layout version byte.
func (s HeadSpec) Width() int {
	w := 1
	for _, f := range s.Fields() {
		w += f.Width
	}
	return w
}

// Validate checks the parameters and the byte budget.
func (s HeadSpec) Validate() error {
	switch {
	case s.Layout != HeadLayoutV1:
		return fmt.Errorf("models: unknown head layout %d", s.Layout)
	case s.Dim < 1 || s.NearK < 1 || s.Hist < 1 || s.Words < 1 || s.BloomK < 1:
		return errors.New("models: head spec has a non-positive parameter")
	case s.Width() > s.Budget:
		return fmt.Errorf("models: page head is %d B, budget %d B", s.Width(), s.Budget)
	}
	return nil
}

// Head is the decoded page head: the monoid states of one page (or of a merged page range).
type Head struct {
	Tokens int64      // Sum: tokens of the units
	Epochs agg.Range  // MinMax: birth epochs (unit ids until epochs exist)
	Cent   agg.VecSum // SumVec: N = number of units, Sum = sum of the unit centroids (mean = Sum/N)
	Near   agg.Heavy  // TopK: heaviest neighbour pages by edge weight (key = page id)
	Src    agg.Counts // Histogram: units per source kind
	Terms  agg.Bits   // Bloom: rare terms occurring on the page
}

// Units is the number of units aggregated in the head.
func (h Head) Units() uint64 { return h.Cent.N }

// Identity is the empty head.
func (s HeadSpec) Identity() Head {
	return Head{
		Epochs: s.EpochAgg().Identity(),
		Cent:   s.CentAgg().Identity(),
		Near:   s.NearAgg().Identity(),
		Src:    s.SrcAgg().Identity(),
		Terms:  s.TermAgg().Identity(),
	}
}

// Clone copies a head.
func (s HeadSpec) Clone(h Head) Head {
	return Head{
		Tokens: h.Tokens,
		Epochs: h.Epochs,
		Cent:   s.CentAgg().Clone(h.Cent),
		Near:   s.NearAgg().Clone(h.Near),
		Src:    s.SrcAgg().Clone(h.Src),
		Terms:  s.TermAgg().Clone(h.Terms),
	}
}

// Merge folds src into dst field by field (commutative; associative up to the documented limits of TopK and fp32 sums).
func (s HeadSpec) Merge(dst *Head, src Head) {
	dst.Tokens += src.Tokens
	s.EpochAgg().Merge(&dst.Epochs, src.Epochs)
	s.CentAgg().Merge(&dst.Cent, src.Cent)
	s.NearAgg().Merge(&dst.Near, src.Near)
	s.SrcAgg().Merge(&dst.Src, src.Src)
	s.TermAgg().Merge(&dst.Terms, src.Terms)
}

// AddUnit folds one unit into the head: its token count, birth epoch, centroid, source kind bucket and rare-term keys.
func (s HeadSpec) AddUnit(h *Head, tokens int, epoch int64, cent []float32, srcKind int, terms []uint64) {
	h.Tokens += int64(tokens)
	s.EpochAgg().Observe(&h.Epochs, epoch)
	s.CentAgg().Add(&h.Cent, cent)
	s.SrcAgg().Add(h.Src, ((srcKind%s.Hist)+s.Hist)%s.Hist, 1)
	b := s.TermAgg()
	for _, t := range terms {
		b.Add(h.Terms, t)
	}
}

// Encode appends the head: the layout version byte and the fields in order. Width() bytes in total.
func (s HeadSpec) Encode(dst []byte, h Head) []byte {
	dst = append(dst, s.Layout)
	dst = s.TokensAgg().Put(dst, h.Tokens)
	dst = s.EpochAgg().Put(dst, h.Epochs)
	dst = s.CentAgg().Put(dst, h.Cent)
	dst = s.NearAgg().Put(dst, h.Near)
	dst = s.SrcAgg().Put(dst, h.Src)
	dst = s.TermAgg().Put(dst, h.Terms)
	return dst
}

// Decode reads one head and returns the bytes consumed. A foreign layout byte yields ErrHeadLayout; short or non-canonical input the agg errors.
func (s HeadSpec) Decode(src []byte) (Head, int, error) {
	if len(src) < 1 {
		return Head{}, 0, agg.ErrShort
	}
	if src[0] != s.Layout {
		return Head{}, 0, ErrHeadLayout
	}
	p := 1
	var h Head
	var n int
	var err error
	if h.Tokens, n, err = s.TokensAgg().Get(src[p:]); err != nil {
		return Head{}, 0, err
	}
	p += n
	if h.Epochs, n, err = s.EpochAgg().Get(src[p:]); err != nil {
		return Head{}, 0, err
	}
	p += n
	if h.Cent, n, err = s.CentAgg().Get(src[p:]); err != nil {
		return Head{}, 0, err
	}
	p += n
	if h.Near, n, err = s.NearAgg().Get(src[p:]); err != nil {
		return Head{}, 0, err
	}
	p += n
	if h.Src, n, err = s.SrcAgg().Get(src[p:]); err != nil {
		return Head{}, 0, err
	}
	p += n
	if h.Terms, n, err = s.TermAgg().Get(src[p:]); err != nil {
		return Head{}, 0, err
	}
	return h, p + n, nil
}
