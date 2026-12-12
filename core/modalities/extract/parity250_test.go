package extract

// W26 parity / throughput test (T3 acceptance): the 250-atom parity set of baseline/W26_atoms250.json run through CreateExtraction on
// every available platform, compared with the Python reference dump baseline/W26_py_ref250.json (entities 919 / 441 at >= 0.3 /
// > 0.5, relations 1563 / 374 / 59 at > 0.3 / 0.5 / 0.7, strategy "both") and with the W26 Go results
// baseline/W26_go_both_after.json (the 469 atoms/s path). Needs no Python. Throughput of the 250 atoms is logged (the 7536-atom
// W26 timing is a separate run, see baseline/T3-report.md).
//
//   cd modelrunner && go test -timeout 900s -run TestW26Parity250 -v ./modalities/extract

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

type parityRef struct {
	Atoms []struct {
		ID        int                  `json:"id"`
		Entities  []goldEnt            `json:"entities"`
		Relations map[string][]goldRel `json:"relations"`
	} `json:"atoms"`
}

type parityGoAtom struct {
	ID        int       `json:"id"`
	Entities  []goldEnt `json:"entities"`
	Relations []goldRel `json:"relations"`
}

// parityGo holds the W26 Go results: Std = the fp32 standard path (the reference of the fp32 CPU platform), Fast = the fp16
// ROCm fast path (469 atoms/s, the reference of the fp16-weight platforms).
type parityGo struct {
	Std  []parityGoAtom `json:"std"`
	Fast []parityGoAtom `json:"fast"`
}

func loadJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("baseline file missing: %v", err)
	}
	require.NoError(t, json.Unmarshal(b, v))
}

// flipsAt counts relations present in only one of the two sets at threshold thr and requires every such relation to lie within
// margin of the threshold (a rounding flip, not a different result).
func flipsAt(t *testing.T, name string, a, b map[relKey]float32, thr, margin float32) (nA, nB, flips int) {
	t.Helper()
	for k, s := range a {
		if s > thr {
			nA++
			if bs, ok := b[k]; !ok || bs <= thr {
				flips++
				require.LessOrEqualf(t, float32(math.Abs(float64(s-thr))), margin, "%s: relation %v score %.4f only on one side at thr %.2f", name, k, s, thr)
			}
		}
	}
	for k, s := range b {
		if s > thr {
			nB++
			if as, ok := a[k]; !ok || as <= thr {
				flips++
				require.LessOrEqualf(t, float32(math.Abs(float64(s-thr))), margin, "%s: relation %v score %.4f only on one side at thr %.2f", name, k, s, thr)
			}
		}
	}
	return
}

func TestW26Parity250(t *testing.T) {
	var atoms []struct {
		ID   int    `json:"id"`
		Text string `json:"text"`
	}
	loadJSON(t, "../../../../baseline/W26_atoms250.json", &atoms)
	var py parityRef
	loadJSON(t, "../../../../baseline/W26_py_ref250.json", &py)
	var w26 parityGo
	loadJSON(t, "../../../../baseline/W26_go_both_after.json", &w26)
	require.Len(t, atoms, 250)
	texts := make([]string, len(atoms))
	for i, a := range atoms {
		texts[i] = a.Text
	}
	for _, plat := range goldPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) {
			p := newGoldPipeline(t, plat)
			defer p.Close()
			// warm up (kernel / weight conversion), then measure
			_, err := p.CreateExtraction(context.Background(), ExtractInput{Texts: texts[:8], Labels: w26EntLabels, Threshold: 0.3, Relations: w26RelLabels, RelationThreshold: 0.05})
			require.NoError(t, err)
			t0 := time.Now()
			res, err := p.CreateExtraction(context.Background(), ExtractInput{Texts: texts, Labels: w26EntLabels, Threshold: 0.3, Relations: w26RelLabels, RelationThreshold: 0.05})
			require.NoError(t, err)
			d := time.Since(t0)
			t.Logf("%s: %d atoms in %.2fs = %.1f atoms/s", plat, len(texts), d.Seconds(), float64(len(texts))/d.Seconds())

			ref, tol := w26.Std, float32(2e-4) // fp32 platform: the W26 standard path
			if p.g.Engine.GemmWeightType() == backend.QUANT_FP_16 {
				ref, tol = w26.Fast, 2e-3 // fp16 weights: the W26 fast path (its own max difference to Python was 6e-4)
			}
			var e3, e5, same int
			var r3, r5, r7 [2]int
			var maxEnt, maxRel, maxRef float32
			for i, r := range res {
				got := w26Conv(r, atoms[i].ID)
				require.Equal(t, py.Atoms[i].ID, atoms[i].ID)
				// entities: identical sets vs the Python reference (and the W26 Go path), scores close
				ge, pe := entMap(got.Entities), entMap(py.Atoms[i].Entities)
				if len(ge) == len(pe) {
					same++
				}
				for k, ps := range pe {
					gs, ok := ge[k]
					require.Truef(t, ok, "atom %d: Python entity %v (%.3f) missing", i, k, ps)
					maxEnt = max(maxEnt, float32(math.Abs(float64(gs-ps))))
				}
				for k, gs := range ge {
					if _, ok := pe[k]; !ok {
						require.Failf(t, "extra entity", "atom %d: entity %v (%.3f) not in the Python reference", i, k, gs)
					}
					if gs > 0.3 {
						e3++
					}
					if gs > 0.5 {
						e5++
					}
				}
				// relations vs Python ("both") and vs the W26 Go path
				gr, pr := relMap(got.Entities, got.Rels), relMap(py.Atoms[i].Entities, py.Atoms[i].Relations["both"])
				wr := relMap(ref[i].Entities, ref[i].Relations)
				for k, ws := range wr {
					if gs, ok := gr[k]; ok {
						maxRef = max(maxRef, float32(math.Abs(float64(gs-ws))))
					} else {
						require.Lessf(t, ws, float32(0.05+0.002), "atom %d: W26 relation %v (%.4f) missing", i, k, ws)
					}
				}
				ge2 := entMap(ref[i].Entities)
				require.Equalf(t, len(ge2), len(ge), "atom %d: entity count differs from W26", i)
				for k, ws := range ge2 {
					gs, ok := ge[k]
					require.Truef(t, ok, "atom %d: W26 entity %v missing", i, k)
					require.LessOrEqual(t, float32(math.Abs(float64(gs-ws))), tol)
				}
				for k, ps := range pr {
					if gs, ok := gr[k]; ok && ps > 0.3 { // W26 reports the score difference of the relations above 0.3 (below, python-side rounding of label embeddings dominates)
						maxRel = max(maxRel, float32(math.Abs(float64(gs-ps))))
					}
				}
				for ti, thr := range []float32{0.3, 0.5, 0.7} {
					a, b, _ := flipsAt(t, "vs Python", gr, pr, thr, 0.006)
					_, _, _ = flipsAt(t, "vs W26 Go", gr, wr, thr, 0.002)
					cnt := []*[2]int{&r3, &r5, &r7}[ti]
					cnt[0] += a
					cnt[1] += b
				}
			}
			t.Logf("%s entities >0.3 / >0.5: %d / %d (Python 919 / 441), atoms with identical entity sets %d/250, max entity score diff %.5f", plat, e3, e5, same, maxEnt)
			t.Logf("%s relations >0.3 / >0.5 / >0.7: go %d / %d / %d, Python %d / %d / %d, max score diff vs Python %.5f (above 0.3), vs the W26 Go path %.6f", plat, r3[0], r5[0], r7[0], r3[1], r5[1], r7[1], maxRel, maxRef)
			require.Equal(t, 919, e3)
			require.Equal(t, 441, e5)
			require.Equal(t, 374, r5[0])
			require.Equal(t, 59, r7[0])
			require.InDelta(t, 1563, r3[0], 3) // threshold flips (W26: Go 1561 / 1562 vs Python 1563)
			require.LessOrEqual(t, maxRef, tol)
		})
	}
}
