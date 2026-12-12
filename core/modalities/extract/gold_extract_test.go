package extract

// Golden test (W26, T3): the one Go path (CreateExtraction with a batch of one per text and with all texts) on every available platform (cpu, rocm)
// against FIXED outputs of the Python reference packages
// gliner 0.2.29 / glirel 1.2.1 (testdata/w26_gold50.json: 50 real atoms of the repo prose, docs and the BGB; produced by
// gpuer/tests/torchref/extract_ref.py with the local checkpoints, strategy "both", entity threshold 0.3, relation scores
// >= 0.05). Needs no Python; needs the checkpoints in .cache/grapher-models.

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/torchref"
)

type goldEnt struct {
	Start int     `json:"start"`
	End   int     `json:"end"`
	Label string  `json:"label"`
	Score float32 `json:"score"`
}
type goldRel struct {
	Head  int     `json:"head"`
	Tail  int     `json:"tail"`
	Label string  `json:"label"`
	Score float32 `json:"score"`
}
type goldAtom struct {
	ID        int       `json:"id"`
	Src       string    `json:"src"`
	Text      string    `json:"text"`
	Words     []string  `json:"words"`
	Entities  []goldEnt `json:"entities"`
	Relations []goldRel `json:"relations"`
}
type goldFixture struct {
	EntLabels []string   `json:"ent_labels"`
	RelLabels []string   `json:"rel_labels"`
	Atoms     []goldAtom `json:"atoms"`
}

// w26Atom is the Go-side result of one atom in the same shape.
type w26Atom struct {
	ID       int       `json:"id"`
	Words    []string  `json:"words"`
	Entities []goldEnt `json:"entities"`
	Rels     []goldRel `json:"relations"`
}

func w26Conv(r ExtractResult, id int) w26Atom {
	a := w26Atom{ID: id, Words: r.Words}
	for _, e := range r.Entities {
		a.Entities = append(a.Entities, goldEnt{e.Start, e.End, e.Label, e.Score})
	}
	for _, x := range r.Relations {
		a.Rels = append(a.Rels, goldRel{x.HeadIdx, x.TailIdx, x.Relation, x.Score})
	}
	return a
}

func loadGoldFixture(t *testing.T) goldFixture {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "w26_gold50.json"))
	require.NoError(t, err)
	var fx goldFixture
	require.NoError(t, json.Unmarshal(b, &fx))
	require.Len(t, fx.Atoms, 50)
	return fx
}

// goldPlatforms lists the platforms the golden / parity tests run on: the CPU platform always, ROCm when a device is present.
func goldPlatforms(t *testing.T) []gpuer.Platform {
	t.Helper()
	out := []gpuer.Platform{gpuer.PLATFORM_CPU}
	if g, err := gpuer.New(gpuer.PLATFORM_RO_CM); err == nil && g != nil && g.Driver != nil {
		_ = g.Close()
		out = append(out, gpuer.PLATFORM_RO_CM)
	}
	return out
}

func newGoldPipeline(t *testing.T, plat gpuer.Platform) *ExtractPipeline {
	t.Helper()
	p := NewExtractPipeline(plat, requireCheckpoint(t))
	p.RelationModelPath = requireGlirelCheckpoint(t)
	require.NoError(t, p.Load())
	return p
}

// runGoldPaths runs CreateExtraction per text (batch of one) and on all texts (batched) with the fixture's labels.
func runGoldPaths(t *testing.T, p *ExtractPipeline, texts []string, entThr, relThr float32) map[string][]w26Atom {
	t.Helper()
	ctx := context.Background()
	out := map[string][]w26Atom{}
	for i, tx := range texts {
		r, err := p.CreateExtraction(ctx, ExtractInput{Texts: []string{tx}, Labels: w26EntLabels, Threshold: entThr, Relations: w26RelLabels, RelationThreshold: relThr})
		require.NoError(t, err)
		out["run"] = append(out["run"], w26Conv(r[0], i))
	}
	many, err := p.CreateExtraction(ctx, ExtractInput{Texts: texts, Labels: w26EntLabels, Threshold: entThr, Relations: w26RelLabels, RelationThreshold: relThr})
	require.NoError(t, err)
	for i, r := range many {
		out["many"] = append(out["many"], w26Conv(r, i))
	}
	return out
}

var w26EntLabels = []string{"person", "organization", "location", "date", "event", "product", "concept"}
var w26RelLabels = []string{"located in", "part of", "founded by", "works for", "member of", "capital of", "created by", "author of"}

type spanKey struct{ s, e int }
type relKey struct {
	h, t  spanKey
	label string
}

func entMap(es []goldEnt) map[[3]any]float32 {
	m := map[[3]any]float32{}
	for _, e := range es {
		m[[3]any{e.Start, e.End, e.Label}] = e.Score
	}
	return m
}

func relMap(es []goldEnt, rs []goldRel) map[relKey]float32 {
	m := map[relKey]float32{}
	for _, r := range rs {
		if r.Head >= len(es) || r.Tail >= len(es) {
			continue
		}
		h, tl := es[r.Head], es[r.Tail]
		m[relKey{spanKey{h.Start, h.End}, spanKey{tl.Start, tl.End}, r.Label}] = r.Score
	}
	return m
}

// compareToPython checks one Go path against the Python result: identical entity sets (entities within margin of the
// threshold may flip), scores within entTol, and every relation with a score clear of the cutoff present on both sides with
// score difference <= relTol.
func compareToPython(t *testing.T, name string, got []w26Atom, ref []goldAtom, entTol, relTol float32) {
	t.Helper()
	require.Len(t, got, len(ref))
	const entThr, relMin, margin = 0.3, 0.05, 0.02
	var nEnt, nRel int
	var maxEnt, maxRel float32
	for i := range ref {
		ge, re := entMap(got[i].Entities), entMap(ref[i].Entities)
		for k, rs := range re {
			gs, ok := ge[k]
			if !ok {
				require.Lessf(t, rs, float32(entThr+margin), "%s atom %d: entity %v (py score %.3f) missing in Go", name, i, k, rs)
				continue
			}
			nEnt++
			d := float32(math.Abs(float64(gs - rs)))
			maxEnt = max(maxEnt, d)
			require.LessOrEqualf(t, d, entTol, "%s atom %d: entity %v score go %.4f py %.4f", name, i, k, gs, rs)
		}
		for k, gs := range ge {
			if _, ok := re[k]; !ok {
				require.Lessf(t, gs, float32(entThr+margin), "%s atom %d: extra Go entity %v (score %.3f)", name, i, k, gs)
			}
		}
		gr, rr := relMap(got[i].Entities, got[i].Rels), relMap(ref[i].Entities, ref[i].Relations)
		for k, rs := range rr {
			gs, ok := gr[k]
			if !ok {
				require.Lessf(t, rs, float32(relMin+margin), "%s atom %d: relation %v (py %.3f) missing in Go", name, i, k, rs)
				continue
			}
			nRel++
			d := float32(math.Abs(float64(gs - rs)))
			maxRel = max(maxRel, d)
			require.LessOrEqualf(t, d, relTol, "%s atom %d: relation %v score go %.4f py %.4f", name, i, k, gs, rs)
		}
		for k, gs := range gr {
			if _, ok := rr[k]; !ok {
				require.Lessf(t, gs, float32(relMin+margin), "%s atom %d: extra Go relation %v (%.3f)", name, i, k, gs)
			}
		}
	}
	t.Logf("%s: %d entities (max score diff %.5f), %d relations (max score diff %.5f) compared", name, nEnt, maxEnt, nRel, maxRel)
}

// pyResultFromTensors converts the tensors of torchref's extract script ([ent rows: atom,idx,start,end,label,score];
// [rel rows: atom,head,tail,label,score]) into goldAtoms.
func pyResultFromTensors(ents, rels torchref.Tensor, nAtoms int) []goldAtom {
	out := make([]goldAtom, nAtoms)
	for r := 0; r+5 < len(ents.Data); r += 6 {
		d := ents.Data[r : r+6]
		a := int(d[0])
		out[a].Entities = append(out[a].Entities, goldEnt{int(d[2]), int(d[3]), w26EntLabels[int(d[4])], d[5]})
	}
	for r := 0; r+5 < len(rels.Data); r += 6 {
		d := rels.Data[r : r+6]
		a := int(d[0])
		out[a].Relations = append(out[a].Relations, goldRel{int(d[1]), int(d[2]), w26RelLabels[int(d[3])], d[4]})
	}
	return out
}

func TestGoldExtract(t *testing.T) {
	fx := loadGoldFixture(t)
	texts := make([]string, len(fx.Atoms))
	for i, a := range fx.Atoms {
		texts[i] = a.Text
	}
	for _, plat := range goldPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) {
			p := newGoldPipeline(t, plat)
			defer p.Close()
			got := runGoldPaths(t, p, texts, 0.3, 0.05)
			// fp32 platforms agree to ~1e-5, fp16-weight platforms (GPU matrix units) to ~1e-3
			tol := float32(0.001)
			if p.g.Engine.GemmWeightType() == backend.QUANT_FP_16 {
				tol = 0.01
			}
			compareToPython(t, plat.String()+"/run", got["run"], fx.Atoms, tol, tol)
			compareToPython(t, plat.String()+"/many", got["many"], fx.Atoms, tol, tol)
		})
	}
}
