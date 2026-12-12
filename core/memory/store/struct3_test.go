package store

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// struct3_test.go (W3.5): the structure over the sealed runs behaves like the structure in RAM, the open reads no unit, the page routing keeps the recall,
// and the provenance counters of the overview equal a brute-force count over the raw blocks.

// toyBlocks cuts baseline/endless-corpus.txt into blocks of 32 toy tokens: the corpus words become token ids (first occurrence order, offset 100000), the
// toy detokenizer renders them as "w1xxxxx". Returns the blocks, the texts the structure sees and the questions over them.
func toyBlocks(t testing.TB, nq int) ([]*models.Block, []string, []goldQ) {
	t.Helper()
	_, texts := corpusBlocks(t) // blocks of 128 corpus tokens
	ids := map[string]int32{}
	var blocks []*models.Block
	var out []string
	for _, tx := range texts {
		var toks []int32
		for _, w := range Tokenize(tx) {
			id, ok := ids[w]
			if !ok {
				id = int32(100000 + len(ids))
				ids[w] = id
			}
			toks = append(toks, id)
		}
		for i := 0; i+32 <= len(toks); i += 32 {
			blocks = append(blocks, &models.Block{Tokens: toks[i : i+32]})
			out = append(out, structText(toks[i:i+32]))
		}
	}
	keys := make([]uint64, len(out))
	for i := range keys {
		keys[i] = uint64(i)
	}
	return blocks, out, equivQuestions("toy", keys, out, nq, 11)
}

// ingestToy stores the blocks as documents of 16 blocks each (doc ids are paths of a few directories) through the ingest hook of the structure.
func ingestToy(t testing.TB, sc *Scope, blocks []*models.Block) {
	t.Helper()
	byDoc := map[string][]*models.Block{}
	var docs []models.Document
	for d := 0; d*16 < len(blocks); d++ {
		id := fmt.Sprintf("dir%d/sub%d/file%d.txt", d%3, d%5, d)
		byDoc[id] = blocks[d*16 : min(len(blocks), (d+1)*16)]
		docs = append(docs, models.Document{ID: id, Version: 1})
	}
	if _, err := Documents(sc, docs, func(d models.Document) ([]*models.Block, error) { return byDoc[d.ID], nil }, 1); err != nil {
		t.Fatal(err)
	}
}

func recallAt(qs []goldQ, k int, answer func(q goldQ) []uint64) (hit int) {
	for _, q := range qs {
		for i, key := range answer(q) {
			if i < k && key == q.Gold {
				hit++
				break
			}
		}
	}
	return
}

// TestStructureSealedEqualsTail: the structure that went through several seals, merges and a restart answers every question exactly like a structure that
// never left the RAM (same units, same rows, same scores).
func TestStructureSealedEqualsTail(t *testing.T) {
	cfg := testCfg()
	cfg.SoftUnits = 30
	cfg.CompactRuns = 3
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	docs := corpusDocs(21, 0, 24, 8)
	e.ingest(t, docs)
	if e.m.Global().cs.seals.Load() < 3 {
		t.Fatalf("expected several seals: %d", e.m.Global().cs.seals.Load())
	}
	ram := ramMem()
	w := ram.AcquireWriter()
	b := w.Begin(0)
	refs := e.m.Global().allRefs()
	idx := map[uint64]uint64{}
	for i, r := range refs {
		blk, err := e.m.Global().ReadBlock(r)
		if err != nil {
			t.Fatal(err)
		}
		idx[uint64(r)] = uint64(i)
		b.Block(models.Ref(i), structText(blk.Tokens))
	}
	b.Commit()
	w.Close()
	qs := []string{"w105 w110 w111", "w230 w231 w3", "w510 w511 w512 w300", "w0 w1 w2", "w150 w151", "w600 w333", "w412 w415 w410 w5"}
	compare := func(what string, pm *Memory) {
		sa, sb := settled(pm), settled(ram)
		defer sa.Close()
		defer sb.Close()
		for _, q := range qs {
			ha, hb := sa.Query(q, 8), sb.Query(q, 8)
			if len(ha) != len(hb) {
				t.Fatalf("%s %q: %d vs %d hits", what, q, len(ha), len(hb))
			}
			for i := range ha {
				if idx[ha[i].Key] != hb[i].Key || ha[i].Score != hb[i].Score || ha[i].Seed != hb[i].Seed {
					t.Fatalf("%s %q hit %d: block %d score %v vs block %d score %v", what, q, i, idx[ha[i].Key], ha[i].Score, hb[i].Key, hb[i].Score)
				}
			}
		}
	}
	compare("sealed", e.pm)
	if err := e.m.Close(); err != nil {
		t.Fatal(err)
	}
	e2 := openStructEnv(t, dir, cfg)
	defer e2.m.Close()
	compare("reopened", e2.pm)
}

// TestOpenReadsNoUnit: attaching the structure of a sealed store reads no unit page, no adjacency row and no posting; the first question reads pages.
func TestOpenReadsNoUnit(t *testing.T) {
	cfg := testCfg()
	cfg.SoftUnits = 40
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	e.ingest(t, corpusDocs(5, 0, 20, 8))
	if err := e.m.Close(); err != nil {
		t.Fatal(err)
	}
	before := UnitPageReads.Load()
	e2 := openStructEnv(t, dir, cfg)
	defer e2.m.Close()
	if got := UnitPageReads.Load() - before; got != 0 {
		t.Fatalf("opening the structure read %d unit pages", got)
	}
	m := e2.pm.idx.bi.M
	if m.sealed != m.nUnits || len(m.tail) != 0 {
		t.Fatalf("after a clean close the whole structure is sealed: %d of %d units, %d in the tail", m.sealed, m.nUnits, len(m.tail))
	}
	if hit, miss := m.G.CacheStats(); hit+miss != 0 {
		t.Fatalf("opening read %d adjacency rows", hit+miss)
	}
	if len(e2.queries(t)[0]) == 0 {
		t.Fatal("no answer")
	}
	if UnitPageReads.Load() == before {
		t.Fatal("a question must read unit pages")
	}
}

// TestPageRoutingKeepsRecall: with the scan limited to a few pages (routing by head centroid) the needle questions are still answered; the recall is compared
// with the exact scan. The structure is built under the same limits (the similarity edges look at a few pages too).
func TestPageRoutingKeepsRecall(t *testing.T) {
	blocks, texts, qs := toyBlocks(t, 120)
	run := func(scanAll, queryPages, linkPages int) (r1, r8 int, pages int) {
		cfg := testCfg()
		cfg.SoftUnits = 200
		cfg.ScanAll, cfg.QueryPages, cfg.LinkPages = scanAll, queryPages, linkPages
		e := openStructEnv(t, t.TempDir(), cfg)
		defer e.m.Close()
		ingestToy(t, e.m.Global(), blocks)
		keys := e.m.Global().allRefs()
		pos := map[uint64]uint64{}
		for i, r := range keys {
			pos[uint64(r)] = uint64(i)
		}
		if err := e.m.Global().Flush(); err != nil {
			t.Fatal(err)
		}
		sn := settled(e.pm)
		defer sn.Close()
		ans := func(q goldQ) []uint64 {
			var out []uint64
			for _, h := range sn.Query(q.Q, 8) {
				out = append(out, pos[h.Key])
			}
			return out
		}
		d := e.pm.idx.bi.M.disk
		if d != nil {
			pages = d.pages()
		}
		return recallAt(qs, 1, ans), recallAt(qs, 8, ans), pages
	}
	_ = texts
	e1, e8, pages := run(1<<20, 1<<20, 1<<20)
	if pages < 4 {
		t.Fatalf("the test needs several unit pages, got %d", pages)
	}
	r1, r8, _ := run(2, 3, 2)
	t.Logf("%d questions, %d unit pages: exact recall@1 %d @8 %d; routed (2 pages exact, then 3 query pages / 2 link pages) recall@1 %d @8 %d", len(qs), pages, e1, e8, r1, r8)
	if r8*10 < e8*9 {
		t.Fatalf("routing loses recall@8: %d vs %d", r8, e8)
	}
	if r1*10 < e1*8 {
		t.Fatalf("routing loses recall@1: %d vs %d", r1, e1)
	}
}

// TestOverviewMatchesBruteForce: the provenance counters of the overview (sources, blocks, tokens, per directory) equal a count over the raw blocks after
// ingest, re-ingest (new versions), dedup across sources and forgetting.
func TestOverviewMatchesBruteForce(t *testing.T) {
	for seed := int64(1); seed <= 4; seed++ {
		t.Run(fmt.Sprintf("seed%d", seed), func(t *testing.T) { overviewProperty(t, seed) })
	}
}

func overviewProperty(t *testing.T, seed int64) {
	cfg := testCfg()
	cfg.SoftUnits = 25
	e := openStructEnv(t, t.TempDir(), cfg)
	defer e.m.Close()
	sc := e.m.Global()
	rng := rand.New(rand.NewSource(seed))
	// the model: block content key -> tokens; per source the set of content keys it references; live blocks
	type model struct {
		src  map[string]map[string]bool
		live map[string]int // content key -> tokens
	}
	md := model{src: map[string]map[string]bool{}, live: map[string]int{}}
	content := func(toks []int32) string { return fmt.Sprint(toks) }
	mkBlocks := func(seed, n int, shared bool) []*models.Block {
		var bl []*models.Block
		for i := 0; i < n; i++ {
			var toks []int32
			base := int32(100 * (seed%7 + 1))
			if shared && i%3 == 0 {
				base = 9000 + int32(i) // identical content in several sources: the blocks deduplicate
			} else {
				base += int32(seed*37 + i*5)
			}
			for k := 0; k < 8+rng.Intn(3)*4; k++ {
				if shared && i%3 == 0 {
					toks = append(toks, base+int32(k))
				} else {
					toks = append(toks, base+int32(rng.Intn(40)))
				}
			}
			bl = append(bl, &models.Block{Tokens: toks})
		}
		return bl
	}
	names := []string{"a/x.go", "a/y.go", "a/b/z.go", "a/b/c/w.go", "d/m.md", "d/n.md", "e.txt", "f/g/h/i.go"}
	put := func(name string, ver uint32, bl []*models.Block) {
		_, _, refs, err := sc.ReplaceSourceRefs(name, ver, bl)
		if err != nil {
			t.Fatal(err)
		}
		_ = refs
		old := md.src[name]
		cur := map[string]bool{}
		for _, b := range bl {
			k := content(b.Tokens)
			cur[k] = true
			md.live[k] = len(b.Tokens)
		}
		for k := range old { // blocks only the old version had are gone (everywhere)
			if !cur[k] {
				delete(md.live, k)
			}
		}
		md.src[name] = cur
	}
	for i, n := range names {
		put(n, 1, mkBlocks(i, 4+i%3, i%2 == 0))
	}
	put("a/x.go", 2, mkBlocks(40, 3, true)) // a new version
	put("d/m.md", 2, mkBlocks(41, 2, false))
	if _, err := sc.ForgetSource("e.txt"); err != nil {
		t.Fatal(err)
	}
	for k := range md.src["e.txt"] {
		delete(md.live, k)
	}
	check := func(what string) {
		sn := e.pm.Snapshot(SnapOpts{})
		defer sn.Close()
		ov := sn.Overview(OverviewOpts{Depth: 3, MaxDirs: 100})
		wantSrc := map[string][2]int64{} // name -> blocks, tokens
		var blocks, tokens int64
		for k, n := range md.live {
			blocks++
			tokens += int64(n)
			_ = k
		}
		for name, ks := range md.src {
			var b, tk int64
			for k := range ks {
				if n, ok := md.live[k]; ok {
					b++
					tk += int64(n)
				}
			}
			if b > 0 {
				wantSrc[name] = [2]int64{b, tk}
			}
		}
		if ov.Sources != len(wantSrc) || ov.Blocks != blocks || ov.Tokens != tokens {
			t.Fatalf("%s: overview says %d sources / %d blocks / %d tokens, brute force %d / %d / %d", what, ov.Sources, ov.Blocks, ov.Tokens, len(wantSrc), blocks, tokens)
		}
		wantDir := map[string]*models.DirStat{}
		for name, v := range wantSrc {
			for _, d := range dirOf(name) {
				if strings.Count(d, "/")+1 > 3 {
					continue
				}
				ds := wantDir[d]
				if ds == nil {
					ds = &models.DirStat{Path: d}
					wantDir[d] = ds
				}
				ds.Sources++
				ds.Blocks += v[0]
				ds.Tokens += v[1]
			}
		}
		if len(ov.Dirs) != len(wantDir) {
			t.Fatalf("%s: %d directories, brute force %d", what, len(ov.Dirs), len(wantDir))
		}
		for _, d := range ov.Dirs {
			w := wantDir[d.Path]
			if w == nil || w.Sources != d.Sources || w.Blocks != d.Blocks || w.Tokens != d.Tokens {
				t.Fatalf("%s: directory %s: %+v, brute force %+v", what, d.Path, d, w)
			}
		}
		if ov.FirstMs == 0 || ov.LastMs < ov.FirstMs {
			t.Fatalf("%s: write times [%d,%d]", what, ov.FirstMs, ov.LastMs)
		}
		for _, d := range ov.Dirs {
			if d.FirstMs != 0 && (d.FirstMs < ov.FirstMs || d.LastMs > ov.LastMs || d.LastMs < d.FirstMs) {
				t.Fatalf("%s: directory %s times [%d,%d] outside [%d,%d]", what, d.Path, d.FirstMs, d.LastMs, ov.FirstMs, ov.LastMs)
			}
		}
		if !sort.SliceIsSorted(ov.Dirs, func(i, j int) bool {
			return ov.Dirs[i].Tokens > ov.Dirs[j].Tokens || ov.Dirs[i].Tokens == ov.Dirs[j].Tokens && ov.Dirs[i].Path < ov.Dirs[j].Path
		}) {
			t.Fatalf("%s: directories not ordered by tokens", what)
		}
	}
	check("tail")
	if err := sc.Flush(); err != nil {
		t.Fatal(err)
	}
	check("sealed")
	put("a/b/z.go", 2, mkBlocks(50, 3, false))
	if _, err := sc.ForgetSource("d/n.md"); err != nil {
		t.Fatal(err)
	}
	for k := range md.src["d/n.md"] {
		delete(md.live, k)
	}
	check("sealed + tail")
	if _, err := sc.Compact(); err != nil {
		t.Fatal(err)
	}
	check("compacted")
}

// TestOrientationHasProvenanceAndTopics: the orientation map of a multi-source scope starts with the largest directories and then lists topics.
func TestOrientationHasProvenanceAndTopics(t *testing.T) {
	blocks, _, _ := toyBlocks(t, 4)
	cfg := testCfg()
	e := openStructEnv(t, t.TempDir(), cfg)
	defer e.m.Close()
	ingestToy(t, e.m.Global(), blocks)
	sn := settled(e.pm)
	defer sn.Close()
	mp := sn.Orientation(120, 12)
	var dirs, topics, words int
	for _, m := range mp {
		words += len(strings.Fields(m.Text))
		switch m.Kind {
		case models.MapDir:
			dirs++
			if !strings.Contains(m.Text, "sources") {
				t.Fatalf("directory line %q", m.Text)
			}
		case models.MapTopic:
			topics++
		}
	}
	if dirs == 0 || topics == 0 || words > 120 {
		t.Fatalf("map has %d directory lines, %d topics, %d words:\n%v", dirs, topics, words, mp)
	}
	if mp[0].Kind != models.MapDir {
		t.Fatalf("the first line is not a directory: %+v", mp[0])
	}
	ov := sn.Overview(OverviewOpts{})
	if ov.Units != e.pm.idx.bi.M.NumUnits() || len(ov.Topics) == 0 || ov.Sources != (len(blocks)+15)/16 {
		t.Fatalf("overview %+v", ov)
	}
}

// TestPurgeLiveEqualsReplay: a purge that is only in the WAL (crash) or in a sealed run (clean close) gives the structure the live purge gave it: same
// counters, same vocabulary (the purged words are blank), same rows (no row points to a purged unit), and the purged text is not retrievable.
func TestPurgeLiveEqualsReplay(t *testing.T) {
	for _, mode := range []string{"clean", "crash"} {
		t.Run(mode, func(t *testing.T) {
			cfg := testCfg()
			dir := t.TempDir()
			e := openStructEnv(t, dir, cfg)
			e.ingest(t, corpusDocs(31, 0, 7, 8))
			e.queries(t) // settle
			sc := e.m.Global()
			ids, err := sc.sourceIDs("doc3", -1)
			if err != nil || len(ids) == 0 {
				t.Fatalf("doc3: %v %v", ids, err)
			}
			removed := map[models.Ref]bool{}
			for _, id := range ids {
				removed[sc.cs.ref(id)] = true
			}
			if _, err := sc.ForgetSource("doc3"); err != nil {
				t.Fatal(err)
			}
			x := e.pm.idx
			x.lockW()
			rec, refeed := x.bi.purge(removed, func(key uint64) bool { return sc.Live(models.Ref(key)) })
			if rec == nil || len(rec.units) == 0 {
				x.unlockW()
				t.Fatal("nothing was purged")
			}
			x.rec.purges = append(x.rec.purges, *rec)
			if err := x.persistLocked(); err != nil {
				x.unlockW()
				t.Fatal(err)
			}
			x.unlockW()
			m := x.bi.M
			for _, u := range rec.units {
				if r := m.G.Row(u.id); r.Len() != 0 {
					t.Fatalf("purged unit %d still has %d edges", u.id, r.Len())
				}
			}
			for u := 0; u < m.nUnits; u++ {
				for _, to := range m.G.Row(int32(u)).To {
					if _, dead := m.deadU[to]; dead {
						t.Fatalf("unit %d points to the purged unit %d", u, to)
					}
				}
			}
			_ = refeed
			sig := structSig(x)
			if mode == "clean" {
				if err := e.m.Close(); err != nil {
					t.Fatal(err)
				}
			} else {
				crash(e.m)
			}
			e2 := openStructEnv(t, dir, cfg)
			defer e2.m.Close()
			if got := structSig(e2.pm.idx); got != sig {
				t.Fatalf("the purged structure differs after the %s restart", mode)
			}
			if len(e2.pm.idx.bi.M.deadU) != len(rec.units) {
				t.Fatalf("%d purged units after the restart, %d before", len(e2.pm.idx.bi.M.deadU), len(rec.units))
			}
			sn := settled(e2.pm)
			defer sn.Close()
			for _, h := range sn.Query("w105 w110 w111 w230", 16) {
				if removed[models.Ref(h.Key)] {
					t.Fatalf("a purged block is still retrievable: %d", h.Key)
				}
			}
		})
	}
}

// TestStructureConcurrentQueryIngest: questions, ingest, seals and merges run at the same time (the structure rebases onto new runs under the readers);
// nothing panics or deadlocks and the final structure answers like a fresh one.
func TestStructureConcurrentQueryIngest(t *testing.T) {
	cfg := testCfg()
	cfg.SoftUnits = 15
	cfg.CompactRuns = 3
	dir := t.TempDir()
	e := openStructEnv(t, dir, cfg)
	stop := make(chan struct{})
	var wg sync.WaitGroup
	errc := make(chan error, 8)
	for r := 0; r < 4; r++ {
		wg.Add(1)
		go func(r int) {
			defer wg.Done()
			q := []string{"w105 w110 w111", "w230 w231 w3", "w510 w511 w512 w300", "w0 w1 w2"}
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				sn := e.pm.Snapshot(SnapOpts{Settle: i%7 == 0})
				_ = sn.Query(q[(i+r)%len(q)], 6)
				_ = sn.Orientation(60, 8)
				_ = sn.Overview(OverviewOpts{})
				sn.Close()
			}
		}(r)
	}
	for d := 0; d < 16; d++ {
		e.ingest(t, corpusDocs(int64(40+d), d, 1, 8))
		if d%5 == 4 {
			if _, err := e.m.Global().Compact(); err != nil {
				errc <- err
			}
		}
	}
	close(stop)
	wg.Wait()
	select {
	case err := <-errc:
		t.Fatal(err)
	default:
	}
	if e.m.Global().cs.seals.Load() < 3 {
		t.Fatalf("expected several seals: %d", e.m.Global().cs.seals.Load())
	}
	q1 := e.queries(t)
	if err := e.m.Close(); err != nil {
		t.Fatal(err)
	}
	e2 := openStructEnv(t, dir, cfg)
	defer e2.m.Close()
	q2 := e2.queries(t)
	stable := make([]bool, len(q1))
	for i := range stable {
		stable[i] = true
	}
	sameAnswers(t, stable, q1, q2)
}
