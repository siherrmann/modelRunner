package llm

import (
	"errors"
	"fmt"
	"slices"

	"github.com/siherrmann/gpuer/backend"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// expertsFormat.go: in which weight format the routed experts live. The rule is the same for every checkpoint and platform: experts keep the format
// they are stored in or are converted like every other weight (weightQuant.go). A format the platform has no expert kernels for is converted to the next larger one that it has, and only when all experts
// together need more memory than there is, as many layers as necessary move to a smaller format.

// expertTierType stands for the tensor type of tier units (backend.MoETierUnit), which name the formats of their matrices themselves.
const expertTierType = ^uint32(0)

// expertQuants are the tensor types that expert kernels may exist for.
var expertQuants = map[uint32]backend.QuantType{
	1: backend.QUANT_FP_16, 30: backend.QUANT_BF_16, 2: backend.QUANT_Q_4_0, 3: backend.QUANT_Q_4_1, 8: backend.QUANT_Q_8_0,
	12: backend.QUANT_Q_4_K, 13: backend.QUANT_Q_5_K, 14: backend.QUANT_Q_6_K, 39: backend.QUANT_MX_FP_4, 142: backend.QUANT_PQ_2_0,
	formats.GGML_TYPE_P5_1: backend.QUANT_P_5_1, formats.TYPE_FP_8_B: backend.QUANT_FP_8_B,
}

// expertSteps are the formats experts move to when memory is short, the best one first. Q4_1 is for rows that are no whole blocks of the K formats.
var expertSteps = []uint32{8, 14, 12, 3}

// expertSubstitutes are the formats that replace one without kernels, the smallest one first.
var expertSubstitutes = []uint32{3, 8, 1}

// expertWeights is a weight format as the expert kernels of a platform read it.
type expertWeights struct {
	quant        gprogram.VMQuantType
	elems, bytes int // values and bytes of a block
}

// expertFormats are the weight formats a platform has expert kernels for, by tensor type. The tier units belong to every platform and are not listed.
type expertFormats map[uint32]expertWeights

// newExpertFormats lists the formats of a platform.
func newExpertFormats(caps backend.MoECaps) expertFormats {
	f := expertFormats{}
	for typ, q := range expertQuants {
		if quant, ok := gprogram.MoEQuant(q); ok && slices.Contains(caps.Formats, q) {
			elems, bytes, _ := backend.MoEBlock(q)
			f[typ] = expertWeights{quant, elems, bytes}
		}
	}
	return f
}

// density is how many bytes a value takes.
func (f expertFormats) density(typ uint32) float64 {
	return float64(f[typ].bytes) / float64(f[typ].elems)
}

// kept is the format in which experts stored as typ, with stored bytes per value, are kept: typ itself, or where that has no kernels the smallest
// substitute that is at least as large, or the largest one there is.
func (f expertFormats) kept(typ uint32, stored float64) (uint32, error) {
	if _, ok := f[typ]; ok || typ == expertTierType {
		return typ, nil
	}
	best, found := uint32(0), false
	for _, to := range expertSubstitutes {
		if _, ok := f[to]; ok {
			best, found = to, true
			if f.density(to) >= stored {
				break
			}
		}
	}
	if !found {
		return 0, fmt.Errorf("the platform has no kernels for experts of tensor type %d nor for a format they could be converted to", typ)
	}
	return best, nil
}

// expertGeometry is the shape of one layer's expert units: gate|up|down back to back. Experts without a gate have the first half of the rows of up in
// the place of gate and the others in that of up.
type expertGeometry struct {
	blocks.ExpertFormat
	downBytes            int64
	gateUpType, downType uint32 // tensor types behind GateUp and Down
	hidden, ff           int    // row widths of gate and up, and of down
	gateless             bool
}

// geometry lays out the units of experts of shape y in the given tensor types.
func (f expertFormats) geometry(y expertLayout, gateUp, down uint32) (expertGeometry, error) {
	g := expertGeometry{gateUpType: gateUp, downType: down, hidden: y.hidden, ff: y.ff, gateless: y.gateless}
	if gateUp == expertTierType {
		mat, unit, err := tierGeometry(y.hidden, y.ff)
		g.MatBytes, g.downBytes = intconv.To[uint32](mat), unit-2*mat
		g.GateUp, g.Down = gprogram.QUANT_MOE_TIER, gprogram.QUANT_MOE_TIER
		return g, err
	}
	bytes := func(typ uint32, width, rows int) (int64, error) {
		w, ok := f[typ]
		if !ok {
			return 0, fmt.Errorf("experts of tensor type %d are not supported", typ)
		}
		if width <= 0 || rows <= 0 || width%w.elems != 0 {
			return 0, fmt.Errorf("expert matrices of %d rows of %d values are no whole blocks of %s (%d values)", rows, width, weightFormatNames[typ], w.elems)
		}
		return int64(width/w.elems*w.bytes) * int64(rows), nil
	}
	mat, errGateUp := bytes(gateUp, y.hidden, y.ff)
	downBytes, errDown := bytes(down, y.ff, y.hidden)
	if err := errors.Join(errGateUp, errDown); err != nil {
		return expertGeometry{}, err
	}
	if g.gateless {
		mat /= 2
	}
	g.MatBytes, g.downBytes, g.GateUp, g.Down = intconv.To[uint32](mat), downBytes, f[gateUp].quant, f[down].quant
	return g, nil
}

// tierGeometry is the largest matrix and the largest unit any combination of the tier formats needs for experts of ff rows of hidden values.
func tierGeometry(hidden, ff int) (matBytes, unitBytes int64, err error) {
	for _, gateUp := range backend.MoETierFormats {
		for _, down := range backend.MoETierFormats {
			_, size, err := backend.MoETierUnit(gateUp, down, hidden, ff)
			if err != nil {
				return 0, 0, fmt.Errorf("tiered experts: %w", err)
			}
			m, _ := backend.MoETierMatBytes(gateUp, ff, hidden)
			matBytes, unitBytes = max(matBytes, m), max(unitBytes, size)
		}
	}
	return matBytes, unitBytes, nil
}

func (g expertGeometry) unitBytes() int64 { return 2*int64(g.MatBytes) + g.downBytes }

// matrices is the place of count matrices (gate, up, down) from first on inside a unit.
func (g expertGeometry) matrices(first, count int) (offset, size int64) {
	offset, size = int64(first)*int64(g.MatBytes), int64(count)*int64(g.MatBytes)
	if first+count == 3 {
		size = g.unitBytes() - offset
	}
	return offset, size
}

// typeOf is the tensor type of matrix m.
func (g expertGeometry) typeOf(m int) uint32 {
	if m == 2 {
		return g.downType
	}
	return g.gateUpType
}

// smaller is the geometry with every matrix converted by quant that gets smaller by it. ok is false, and the geometry g, if none does.
func (f expertFormats) smaller(g expertGeometry, quant weightQuant) (out expertGeometry, ok bool) {
	if g.unitBytes() == 0 || g.gateUpType == expertTierType {
		return g, false
	}
	kernels := func(typ uint32) bool { _, ok := f[typ]; return ok }
	gateUp := quant.smaller(g.gateUpType, f.density(g.gateUpType), g.hidden, kernels)
	down := quant.smaller(g.downType, f.density(g.downType), g.ff, kernels)
	out, err := f.geometry(expertLayout{hidden: g.hidden, ff: g.ff, gateless: g.gateless}, gateUp, down)
	if err != nil || out.unitBytes() >= g.unitBytes() {
		return g, false
	}
	return out, true
}

// units is the shape of the units for every routed layer of a checkpoint, stored how the checkpoint has them.
func (f expertFormats) units(source expertSource, routed []bool) (geometry []expertGeometry, stored []expertLayout, err error) {
	geometry, stored = make([]expertGeometry, len(routed)), make([]expertLayout, len(routed))
	for l := range routed {
		if !routed[l] {
			continue
		}
		y, err := source.layout(l)
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d: %w", l, err)
		}
		var types [3]uint32
		for _, p := range y.parts {
			typ, err := f.kept(p.typ, float64(p.size)/float64(max(1, y.values(p))))
			if err != nil {
				return nil, nil, fmt.Errorf("layer %d: %w", l, err)
			}
			for m := range p.count {
				types[p.first+m] = typ
			}
		}
		if geometry[l], err = f.geometry(y, types[0], types[2]); err != nil {
			return nil, nil, fmt.Errorf("layer %d: %w", l, err)
		}
		for _, p := range y.parts {
			if _, size := geometry[l].matrices(p.first, p.count); p.size <= 0 || (p.typ == types[p.first] && p.size != size) {
				return nil, nil, fmt.Errorf("layer %d: the checkpoint has %d bytes per expert where %s takes %d", l, p.size, weightFormatNames[types[p.first]], size)
			}
		}
		stored[l] = y
	}
	return geometry, stored, nil
}

// fit moves layers to smaller formats, from the last one down, until experts units per layer need no more than capacity bytes. If even the
// smallest format is too large, that is what it returns.
func (f expertFormats) fit(geometry []expertGeometry, experts int, capacity int64) []expertGeometry {
	out, total := slices.Clone(geometry), int64(0)
	for _, g := range out {
		total += int64(experts) * g.unitBytes()
	}
	for _, typ := range expertSteps {
		for l := len(out) - 1; l >= 0 && total > capacity; l-- {
			if g, ok := f.smaller(out[l], weightQuant{types: []uint32{typ}}); ok {
				total -= int64(experts) * (out[l].unitBytes() - g.unitBytes())
				out[l] = g
			}
		}
	}
	return out
}

// expertBudgetStep is how far the free memory has to change until converted experts change their formats, and with them the cache file.
const expertBudgetStep = 512 << 20

// fitInSteps is fit for a capacity that varies a little from start to start: experts that do not fit as they are get the formats for the capacity
// rounded down to a multiple of expertBudgetStep.
func (f expertFormats) fitInSteps(geometry []expertGeometry, experts int, capacity int64) []expertGeometry {
	fitted := f.fit(geometry, experts, capacity)
	if capacity < expertBudgetStep || slices.Equal(fitted, geometry) {
		return fitted
	}
	return f.fit(geometry, experts, capacity-capacity%expertBudgetStep)
}

// convert converts the matrices of every layer by quant.
func (f expertFormats) convert(geometry []expertGeometry, quant weightQuant) []expertGeometry {
	out := slices.Clone(geometry)
	for l, g := range out {
		out[l], _ = f.smaller(g, quant)
	}
	return out
}
