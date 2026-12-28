package llm

import (
	"fmt"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// stateSite is one per-sequence slice of a recurrent pool: region b of it starts at off + b*per floats.
type stateSite struct {
	hist bool   // in the history pool (else the state pool)
	off  uint64 // floats: where region 0 of this site starts
	per  uint64 // floats: one region of this site
	what string // names the site in an error
}

// stateLayout is what the sequences of a call keep besides their K/V, in two device pools: the state pool and the pool of convolution
// histories. Unlike K/V it cannot be cut back to an earlier position, it is the running result of every token so far. All sites of a
// pool have the same stride, so a window of regions is a shift of the pool's base.
type stateLayout struct {
	sites                   []stateSite
	stateRow, histRow       uint64 // floats per sequence of every site of each pool
	stateFloats, histFloats uint64 // the whole pools
	// stateOff and histOff are the layer offsets of the hybrids whose layers have one site in each pool.
	stateOff, histOff map[int]uint64
}

// stateLayoutOf lays out the pools for batch sequences of a model with family.recurrent.
func stateLayoutOf(cfg formats.ModelConfig, fam family, batch int) stateLayout {
	switch fam.stack {
	case STACK_INKLING:
		c := inklingGraphConfig(cfg)
		s := stateLayout{}
		offs, stateFloats, histFloats := graphs.InklingConvLayout(c, batch)
		s.stateRow, s.histRow = graphs.InklingConvRowFloats(c)
		s.stateFloats, s.histFloats = stateFloats, histFloats
		for slot, at := range offs {
			for i, off := range at {
				site := stateSite{hist: i >= 2, off: off, per: s.stateRow, what: fmt.Sprintf("convolution history %d of slot %d", i, slot)}
				if site.hist {
					site.per = s.histRow
				}
				s.sites = append(s.sites, site)
			}
		}
		return s
	case STACK_QWEN_4:
		c := qwen4GraphConfig(cfg)
		s := stateLayout{stateRow: c.StateFloats(), histRow: c.HistFloats()}
		var sites []graphs.Qwen4StateSite
		sites, s.stateFloats, s.histFloats = graphs.Qwen4StateLayout(c, batch)
		for _, q := range sites {
			what := "DeltaNet state"
			switch {
			case q.PLE:
				what = "PLE convolution history"
			case q.Hist:
				what = "DeltaNet history"
			}
			s.sites = append(s.sites, stateSite{hist: q.Hist, off: q.Off, per: q.PerSeq, what: fmt.Sprintf("%s of layer %d", what, q.Layer)})
		}
		return s
	}
	taps := max(int(cfg.SSMConvKernel)-1, 0)
	var s stateLayout
	if fam.stack == STACK_NEMO_CHONK {
		d := gprogram.DeltaProduct{Heads: int(cfg.SSMGroupCount), Updates: cfg.NemoChonk.Updates}
		s.stateRow, s.histRow = intconv.To[uint64](d.Heads*gprogram.DELTA_PRODUCT_KEY*gprogram.DELTA_PRODUCT_VALUE), intconv.To[uint64](d.MixedDim()*taps)
	} else {
		v, k, dim := int(cfg.SSMTimeStepRank), int(cfg.SSMGroupCount), int(cfg.SSMStateSize)
		s.stateRow, s.histRow = intconv.To[uint64](v*dim*dim), intconv.To[uint64]((2*k+v)*dim*taps)
	}
	s.stateOff, s.histOff, s.stateFloats, s.histFloats = graphs.DeltaNetLayout(batch, cfg.LayerIsLinearAttn, s.stateRow, s.histRow)
	for l, linear := range cfg.LayerIsLinearAttn {
		if linear {
			s.sites = append(s.sites,
				stateSite{off: s.stateOff[l], per: s.stateRow, what: fmt.Sprintf("DeltaNet state of layer %d", l)},
				stateSite{hist: true, off: s.histOff[l], per: s.histRow, what: fmt.Sprintf("DeltaNet history of layer %d", l)})
		}
	}
	return s
}
