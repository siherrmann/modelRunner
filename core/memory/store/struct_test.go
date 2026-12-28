package store

import (
	"crypto/sha256"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// structText is the toy detokenizer of the tests: token t is the word "w<t>"; a few tokens are punctuation.
func structText(toks []int32) string {
	var sb strings.Builder
	for i, t := range toks {
		if i > 0 {
			sb.WriteByte(' ')
		}
		fmt.Fprintf(&sb, "w%d", t)
	}
	return sb.String()
}

// corpusDocs builds documents of blocks over topics: topic k uses the word range [100k, 100k+60) plus a few common words.
func corpusDocs(seed int64, firstDoc, nDocs, blocksPerDoc int) []models.Document {
	rng := rand.New(rand.NewSource(seed))
	var docs []models.Document
	for d := 0; d < nDocs; d++ {
		topic := (firstDoc + d) % 7
		var toks []int32
		for i := 0; i < blocksPerDoc*32; i++ {
			if rng.Intn(10) == 0 {
				toks = append(toks, int32(rng.Intn(12))) // common words
			} else {
				toks = append(toks, int32(100*(topic+1)+rng.Intn(60)))
			}
		}
		docs = append(docs, models.Document{ID: fmt.Sprintf("doc%d", firstDoc+d), Version: 1, Meta: map[string]string{"toks": fmt.Sprint(toks)}, Text: ""})
		docs[len(docs)-1].Meta["title"] = fmt.Sprintf("t%d", firstDoc+d)
		_ = toks
		docTokens[docs[len(docs)-1].ID] = toks
	}
	return docs
}

var docTokens = map[string][]int32{}

func weaveToy(doc models.Document) ([]*models.Block, error) {
	toks := docTokens[doc.ID]
	var bl []*models.Block
	for i := 0; i+32 <= len(toks); i += 32 {
		bl = append(bl, &models.Block{Tokens: append([]int32(nil), toks[i:i+32]...)})
	}
	return bl, nil
}

// structSig is a bit-exact signature of everything the structure persists: counters, vocabulary, units (with words, blocks, centroid), graph rows with
// their channel values, the open unit, the segmenter state.
func structSig(x *index) string {
	m := x.bi.M
	h := sha256.New()
	fmt.Fprintf(h, "words %d toks %d units %d blocks %d lastkey %d open %d dirty %v\n", m.voc.n(), m.nToks, m.nUnits, x.bi.nBlock, x.bi.lastKey, m.open, x.bi.dirty)
	for i := 0; i < m.voc.n(); i++ {
		w := m.voc.word(uint32(i))
		fmt.Fprintf(h, "%s,", w)
	}
	m.EachUnit(func(u *models.Unit) bool {
		r := append([]uint32(nil), u.Rare...)
		sort.Slice(r, func(i, j int) bool { return r[i] < r[j] })
		fmt.Fprintf(h, "u%d[%d,%d)%v%q%v%v%v", u.ID, u.Start, u.End, r, u.Text, u.Words, u.Blocks, u.BlockOff)
		for _, c := range u.Cent {
			fmt.Fprintf(h, "%08x", math.Float32bits(c))
		}
		return true
	})
	for u := 0; u < m.nUnits; u++ {
		r := m.G.Row(int32(u))
		fmt.Fprintf(h, "row%d", u)
		for i, t := range r.To {
			fmt.Fprintf(h, "(%d", t)
			for _, c := range r.Channels(i) {
				fmt.Fprintf(h, ",%08x", math.Float32bits(c))
			}
			fmt.Fprint(h, ")")
		}
	}
	fmt.Fprintf(h, "cnt %v df %v buf %v blks %v sums %v", m.cnt, m.df, m.buf, m.blks, m.sumUnits)
	s := m.seg
	fmt.Fprintf(h, "seg %d %d %v %v %v %d %d %d %d", s.r.N, s.tot, s.mean, s.m2, s.cnt, s.last, s.prv, s.bi.n, len(s.sig))
	var bg []string
	s.bi.each(func(k uint64, v uint32) { bg = append(bg, fmt.Sprintf("%d:%d", k, v)) })
	sort.Strings(bg)
	fmt.Fprint(h, bg)
	for _, f := range s.r.vecs {
		fmt.Fprintf(h, "%08x", math.Float32bits(f))
	}
	return fmt.Sprintf("%x", h.Sum(nil)[:12])
}

// boundaries lists the unit ranges (the deterministic part of the structure: it depends on the stream only).
func boundaries(x *index) [][2]int {
	var out [][2]int
	x.bi.M.EachUnit(func(u *models.Unit) bool {
		if u.Start >= 0 {
			out = append(out, [2]int{u.Start, u.End})
		}
		return true
	})
	return out
}

func hitKeys(hs []models.BlockHit) string {
	var sb strings.Builder
	for _, h := range hs {
		fmt.Fprintf(&sb, "%d:%.6f ", h.Key, h.Score)
	}
	return sb.String()
}

type structEnv struct {
	m  *Manager
	ms *Memories
	pm *Memory
}

func openStructEnv(t *testing.T, dir string, cfg Config) *structEnv {
	t.Helper()
	m, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	ms := NewMemories(m, dir, structText)
	if err := ms.OpenGlobalIndex(); err != nil {
		t.Fatal(err)
	}
	return &structEnv{m, ms, ms.Global()}
}

func (e *structEnv) ingest(t *testing.T, docs []models.Document) {
	t.Helper()
	if _, err := Documents(e.m.Global(), docs, weaveToy, 1); err != nil {
		t.Fatal(err)
	}
}

func (e *structEnv) queries(t *testing.T) []string {
	t.Helper()
	snap := e.pm.Snapshot(SnapOpts{Settle: true})
	defer snap.Close()
	var out []string
	for _, q := range []string{"w105 w110 w111", "w230 w231 w3", "w510 w511 w512 w300", "w0 w1 w2"} {
		out = append(out, hitKeys(snap.Query(q, 6)))
	}
	return out
}

// sameAnswers compares two answer lists: the queries whose answer is stable on the live structure (the seed selection breaks ties by map order, which
// is the retrieval code's own nondeterminism, not the store's) must be equal, the others must at least share most hits.
func sameAnswers(t *testing.T, stable []bool, a, b []string) {
	t.Helper()
	for i := range a {
		if stable[i] {
			if a[i] != b[i] {
				t.Fatalf("query %d changed over the restart: %s | %s", i, a[i], b[i])
			}
			continue
		}
		ka, kb := map[string]bool{}, map[string]bool{}
		for _, f := range strings.Fields(a[i]) {
			ka[strings.Split(f, ":")[0]] = true
		}
		common := 0
		for _, f := range strings.Fields(b[i]) {
			k := strings.Split(f, ":")[0]
			kb[k] = true
			if ka[k] {
				common++
			}
		}
		if common*3 < 2*max(len(ka), len(kb)) {
			t.Fatalf("query %d: hit sets differ too much over the restart: %s | %s", i, a[i], b[i])
		}
	}
}

// TestStructureLiveEqualsReplay: the persisted structure is bit-identical to the live one after a clean restart (runs only) and after a crash (WAL
// replay), and the unit boundaries of a restarted run equal those of a run that never restarted (design R1).
func TestStructureLiveEqualsReplay(t *testing.T) {
	for _, mode := range []string{"clean", "crash"} {
		t.Run(mode, func(t *testing.T) {
			cfg := testCfg()
			dir := t.TempDir()
			e := openStructEnv(t, dir, cfg)
			e.ingest(t, corpusDocs(1, 0, 6, 8))
			qLive := e.queries(t) // settles
			stable := make([]bool, len(qLive))
			for i := range stable {
				stable[i] = true
			}
			for r := 0; r < 6; r++ {
				for i, q := range e.queries(t) {
					if q != qLive[i] {
						stable[i] = false
					}
				}
			}
			sigLive := structSig(e.pm.idx)
			if e.pm.idx.bi.M.NumUnits() < 10 {
				t.Fatalf("expected a structure with several units, got %d", e.pm.idx.bi.M.NumUnits())
			}
			if mode == "clean" {
				if err := e.m.Close(); err != nil {
					t.Fatal(err)
				}
			} else {
				crash(e.m)
			}
			e2 := openStructEnv(t, dir, cfg)
			if sig := structSig(e2.pm.idx); sig != sigLive {
				t.Fatalf("structure after %s restart differs from the live one", mode)
			}
			if mode == "crash" && e2.m.Global().Stats().TailBatches == 0 {
				t.Fatal("the crash run must replay a tail")
			}
			if mode == "clean" && e2.m.Global().Stats().TailBatches != 0 {
				t.Fatal("a clean close must leave nothing to replay")
			}
			sameAnswers(t, stable, qLive, e2.queries(t))
			// ingestion continues exactly where the segmenter stopped: boundaries equal a run that never restarted
			more := corpusDocs(2, 6, 4, 8)
			e2.ingest(t, more)
			_ = e2.queries(t)
			ref := openStructEnv(t, t.TempDir(), cfg)
			ref.ingest(t, corpusDocs(1, 0, 6, 8))
			_ = ref.queries(t)
			ref.ingest(t, corpusDocs(2, 6, 4, 8))
			_ = ref.queries(t)
			b1, b2 := boundaries(e2.pm.idx), boundaries(ref.pm.idx)
			if fmt.Sprint(b1) != fmt.Sprint(b2) {
				t.Fatalf("unit boundaries changed by the restart:\n%v\n%v", b1, b2)
			}
			sig2 := structSig(e2.pm.idx)
			if err := e2.m.Close(); err != nil {
				t.Fatal(err)
			}
			e3 := openStructEnv(t, dir, cfg)
			defer e3.m.Close()
			if structSig(e3.pm.idx) != sig2 {
				t.Fatal("structure differs after the second restart")
			}
			_ = ref.m.Close()
		})
	}
}

// bodyOf returns the bytes of a private sub-record.
func bodyOf(s models.WALRawSub) []byte { return s.Body }

func Test_decFeeds(t *testing.T) {
	fs := []feedRec{{key: 1 << 40, words: []uint32{1, 300}}, {key: 7, words: []uint32{2}}}
	b := bodyOf(encFeeds(fs))
	t.Run("round trip", func(t *testing.T) {
		got, err := decFeeds(b)
		require.NoError(t, err)
		assert.Equal(t, fs, got)
	})
	t.Run("every cut record is an error", func(t *testing.T) {
		assert.Equal(t, -1, firstBadCut(b, func(b []byte) error { _, err := decFeeds(b); return err }))
	})
	t.Run("impossible counts", func(t *testing.T) {
		_, err := decFeeds([]byte{100})
		assert.ErrorIs(t, err, errShort)
		_, err = decFeeds([]byte{1, 5, 100})
		assert.ErrorIs(t, err, errShort)
	})
}

func Test_decSummaries(t *testing.T) {
	us := []*models.Unit{{ID: 4, Start: -1, End: -1, Text: "sum", Cent: []float32{1, 0.5}}}
	b := bodyOf(encSummaries(us))
	t.Run("round trip", func(t *testing.T) {
		got, err := decSummaries(b)
		require.NoError(t, err)
		assert.Equal(t, us, got)
	})
	t.Run("every cut record is an error", func(t *testing.T) {
		assert.Equal(t, -1, firstBadCut(b, func(b []byte) error { _, err := decSummaries(b); return err }))
	})
	t.Run("an impossible count", func(t *testing.T) {
		_, err := decSummaries([]byte{100})
		assert.ErrorIs(t, err, errShort)
	})
}

func Test_decUnitBlocks(t *testing.T) {
	b := bodyOf(encUnitBlocks([]*models.Unit{{ID: 4, Blocks: []uint64{9, 10}, BlockOff: []int32{0, 30}}, {ID: 5}}))
	t.Run("round trip", func(t *testing.T) {
		got, err := decUnitBlocks(b)
		require.NoError(t, err)
		assert.Equal(t, map[int32]unitBlocks{4: {[]uint64{9, 10}, []int32{0, 30}}, 5: {[]uint64{}, []int32{}}}, got)
	})
	t.Run("every cut record is an error", func(t *testing.T) {
		assert.Equal(t, -1, firstBadCut(b, func(b []byte) error { _, err := decUnitBlocks(b); return err }))
	})
	t.Run("impossible counts", func(t *testing.T) {
		_, err := decUnitBlocks([]byte{100})
		assert.ErrorIs(t, err, errShort)
		_, err = decUnitBlocks([]byte{1, 4, 100})
		assert.ErrorIs(t, err, errShort)
	})
}

func Test_decPurges(t *testing.T) {
	ps := []purgeRec{{units: []purgedUnit{{id: 3, words: []uint32{1, 2}}, {id: 8}}, blank: []uint32{2}}}
	b := bodyOf(encPurges(ps))
	t.Run("round trip", func(t *testing.T) {
		got, err := decPurges(b)
		require.NoError(t, err)
		assert.Equal(t, ps, got)
	})
	t.Run("every cut record is an error", func(t *testing.T) {
		assert.Equal(t, -1, firstBadCut(b, func(b []byte) error { _, err := decPurges(b); return err }))
	})
	t.Run("impossible counts", func(t *testing.T) {
		for _, b := range [][]byte{{100}, {1, 100}, {1, 1, 3, 100}, {1, 0, 100}} {
			_, err := decPurges(b)
			assert.ErrorIs(t, err, errShort, "%v", b)
		}
	})
}

func Test_batchToDelta(t *testing.T) {
	t.Run("a batch without structure", func(t *testing.T) {
		d, err := batchToDelta(&models.WALBatch{Unknown: []models.WALRawSub{rawSub(tagStream, nil)}})
		require.NoError(t, err)
		assert.Nil(t, d)
	})
	for name, tag := range map[string]uint8{"feed": tagFeed, "summary": tagSummary, "unit blocks": tagUnitBlocks, "purge": tagPurge, "state": tagStructState} {
		t.Run("a damaged "+name+" record", func(t *testing.T) {
			_, err := batchToDelta(&models.WALBatch{Unknown: []models.WALRawSub{rawSub(tag, []byte{0x80})}})
			assert.ErrorIs(t, err, errShort)
		})
	}
}

func TestStructState_pendingLocked(t *testing.T) {
	t.Run("nothing is pending while the index persists itself", func(t *testing.T) {
		x := fedIndex(3)
		assert.True(t, (&structState{idx: x}).pendingLocked())
		assert.False(t, (&structState{idx: x, holding: true}).pendingLocked())
	})
}

func TestStructState_release(t *testing.T) {
	t.Run("without an index", func(t *testing.T) {
		assert.NotPanics(t, func() {
			(*structState)(nil).release()
			(&structState{}).release()
		})
	})
}

func TestIndex_persistLocked(t *testing.T) {
	t.Run("a structure ahead of a closed log is reported", func(t *testing.T) {
		e := openStructEnv(t, t.TempDir(), testCfg())
		e.ingest(t, corpusDocs(1, 0, 1, 4))
		x := e.pm.idx
		require.NoError(t, e.m.Close())
		x.rec.feeds = append(x.rec.feeds, feedRec{key: 99})
		assert.Error(t, x.persistLocked())
	})
}
