package eval

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/filler"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// scale.go: the scale suite (R1: the memory of an infinite context stays cheap). It replaces memory/internal/cmd/openbench and the acceptance suite R1/scale
// with ONE model-free measurement of the store/2 memory: N tokens (a seeded Zipf stream, 128-token blocks, documents of DocBlocks blocks) are ingested through
// the real pipeline (documents -> store.Scope -> structure index), the directory is closed and measured:
//
//	ingest rate (tokens/s), bytes per token on disk (by file kind), time to OPEN the directory in a COLD child process, resident bytes per token after the
//	open (Go heap and RSS), the time of the first query, the open time again after a CRASH (no seal: the WAL tail is replayed);
//	the crash matrix (the whole workload on a lsm.FaultFS, killed before sampled file system operations, clean and torn writes: every acknowledged document
//	must be there after the reopen) and the kill test (a child process ingests until the parent kills it at random times).
//
// No model, no GPU. The cold open runs in a child process of this program (Env.Self + `--scale-child open`); without Self it is measured in process and marked warm.

const blockTokens = 128

type scaleSuite struct{}

func (scaleSuite) Name() string { return "scale" }
func (scaleSuite) Doc() string {
	return "R1: open time, resident bytes per token, ingest tokens/s, disk bytes per token, crash and kill reopen (no model)"
}
func (scaleSuite) NeedsModel() bool { return false }

// Thresholds: plan section 12 "P3 AN" (open 10M <= 2 s, RAM <= 1 B/token, ingest at 10M >= 3.1k tokens/s, crash tests without loss) and the W35 measurement as
// the regression guard of the disk footprint (19.7 B/token measured, the old store had 108). They are judged only at >= 10M ingested tokens (N = tokens).
func (scaleSuite) Thresholds() []Threshold {
	const src, big = "plan 12 (P3 AN)", 10_000_000
	return []Threshold{
		{Metric: "scale.open_seconds", Op: AtMost, Bound: 2, MinN: big, Source: src},
		{Metric: "scale.open_after_crash_seconds", Op: AtMost, Bound: 2, MinN: big, Source: src},
		{Metric: "scale.open_heap_bytes_per_token", Op: AtMost, Bound: 1, MinN: big, Source: src},
		{Metric: "scale.ingest_tokens_per_s", Op: AtLeast, Bound: 3100, MinN: big, Source: src},
		{Metric: "scale.disk_bytes_per_token", Op: AtMost, Bound: 25, MinN: big, Source: "baseline W35 (19.7 B/token at 10M)"},
		{Metric: "scale.crash_failures", Op: AtMost, Bound: 0, MinN: 1, Source: "crash matrix: no acknowledged document lost"},
		{Metric: "scale.kill_failures", Op: AtMost, Bound: 0, MinN: 1, Source: "kill test: no acknowledged document lost"},
	}
}

func (scaleSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	o := env.Opts
	if o.ScaleTokens <= 0 {
		return Fixture{}, skip("--scale-tokens is 0")
	}
	return Fixture{Hash: HashOf("scale", fmt.Sprint(o.Seed, o.ScaleTokens, o.ScaleStruct, o.DocBlocks, o.CrashEvery, o.KillRounds, blockTokens, zipfVocab)),
		Items: o.ScaleTokens, Info: map[string]any{"tokens": o.ScaleTokens, "struct": o.ScaleStruct, "docBlocks": o.DocBlocks, "stream": "zipf(1.15, 8, vocab 50000), seeded per document"}}, nil
}

const zipfVocab = 50000

// ---- the stream ----

// scaleDoc returns document i (deterministic): its first token is a marker unique to the document, so a lexical query finds it again.
func scaleDoc(i, nBlocks int) []int32 {
	rng := rand.New(rand.NewSource(int64(i)*7919 + 1)) // #nosec G404 -- seeded so that a run can be repeated, not security
	z := rand.NewZipf(rng, 1.15, 8, uint64(zipfVocab-1))
	toks := make([]int32, nBlocks*blockTokens)
	for k := range toks {
		toks[k] = intconv.To[int32](z.Uint64())
	}
	toks[0] = intconv.To[int32](1_000_000 + i)
	return toks
}

type scaleBench struct {
	docBlocks int
	withStr   bool
	softUnits int64
}

func (b scaleBench) weave(doc models.Document) ([]*models.Block, error) {
	var i int
	if _, err := fmt.Sscanf(doc.ID, "doc%d", &i); err != nil {
		return nil, fmt.Errorf("scale document %q: %w", doc.ID, err)
	}
	toks := scaleDoc(i, b.docBlocks)
	var out []*models.Block
	for k := 0; k+blockTokens <= len(toks); k += blockTokens {
		out = append(out, &models.Block{Tokens: toks[k : k+blockTokens]})
	}
	return out, nil
}

func scaleText(toks []int32) string {
	var sb strings.Builder
	for i, t := range toks {
		if i > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString("w")
		sb.WriteString(strconv.Itoa(int(t)))
	}
	return sb.String()
}

func (b scaleBench) cfg() store.Config {
	return store.Config{Tokenizer: "openbench", Dim: 64, SoftUnits: b.softUnits}
}

// open opens the manager and the memories (with the structure index when withStr).
func (b scaleBench) open(d string, c store.Config) (*store.Manager, *store.Memories, error) {
	m, err := store.OpenManager(d, c)
	if err != nil {
		return nil, nil, err
	}
	ms := store.NewMemories(m, d, scaleText)
	if b.withStr {
		if err := ms.OpenGlobalIndex(); err != nil {
			return m, nil, err
		}
	}
	return m, ms, nil
}

func (b scaleBench) ingest(m *store.Manager, i int) error {
	_, err := filler.Documents(m.Global(), []models.Document{{ID: fmt.Sprintf("doc%d", i), Version: 1}}, b.weave, 1)
	return err
}

func (b scaleBench) settle(ms *store.Memories) {
	if b.withStr {
		ms.Global().Snapshot(store.SnapOpts{Settle: true}).Close()
	}
}

// ---- the run ----

type vals map[string]float64

func rnd(x float64) float64 { return float64(int(x*1000+0.5)) / 1000 }

func (scaleSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	o := env.Opts
	b := scaleBench{docBlocks: o.DocBlocks, withStr: o.ScaleStruct}
	res := env.NewResult("scale")
	res.Params = map[string]any{"tokens": o.ScaleTokens, "struct": o.ScaleStruct, "docBlocks": o.DocBlocks, "seed": o.Seed, "crashEvery": o.CrashEvery, "killRounds": o.KillRounds}
	dir, err := env.TempDir("scale-")
	if err != nil {
		return res, err
	}
	defer os.RemoveAll(dir)
	rec := func(name string, v float64, unit string) {
		res.Add(Metric{Name: "scale." + name, Value: v, Unit: unit, N: o.ScaleTokens})
	}

	// build
	ingested, err := scaleBuild(env, b, dir, res, rec)
	if err != nil {
		return res, err
	}
	// cold open of the closed directory, in a child process
	cold, warm, err := scaleOpen(env, b, dir)
	if err != nil {
		return res, err
	}
	scaleRecordOpen(res, rec, cold, "")
	if warm {
		res.Note("the open was measured in this process (no --self child): RSS includes the ingest; the numbers are marked warm")
	}
	// open after a crash: documents after the last seal, the process dies without closing
	crash, err := scaleCrashOpen(env, b, dir, ingested)
	if err != nil {
		return res, err
	}
	scaleRecordOpen(res, rec, crash["open"], "_after_crash")
	rec("tail_wal_bytes_per_token", crash["tail"]["wal_bytes_per_token"], "B/token")
	res.AddTable(Table{Title: "scale", Header: []string{"tokens", "ingest tok/s", "disk B/token", "open s", "open heap B/token", "open RSS B/token", "open after crash s"},
		Rows: [][]string{{fmt.Sprint(ingested), fmt.Sprintf("%.0f", metricValue(res, "scale.ingest_tokens_per_s")), fmt.Sprintf("%.2f", metricValue(res, "scale.disk_bytes_per_token")),
			fmt.Sprintf("%.3f", cold["open_seconds"]), fmt.Sprintf("%.3f", cold["open_heap_bytes_per_token"]), fmt.Sprintf("%.3f", cold["open_rss_bytes_per_token"]),
			fmt.Sprintf("%.3f", crash["open"]["open_seconds"])}}})
	// crash matrix and kill test
	if o.CrashEvery > 0 {
		pts, ops, bad, el := scaleCrashMatrix(b, o.CrashEvery)
		res.Print("crash matrix: %d crash points over %d file-system operations, %d failures, %.1fs\n", pts, ops, bad, el.Seconds())
		res.Add(Metric{Name: "scale.crash_failures", Value: float64(bad), Unit: "points", N: pts})
	}
	if o.KillRounds > 0 {
		bad, n, err := scaleKill(env, b, o.KillRounds, res)
		if err != nil {
			return res, err
		}
		res.Add(Metric{Name: "scale.kill_failures", Value: float64(bad), Unit: "rounds", N: n})
	}
	return res, nil
}

func metricValue(r *Result, name string) float64 {
	for _, m := range r.Metrics {
		if m.Name == name {
			return m.Value
		}
	}
	return 0
}

func scaleRecordOpen(res *Result, rec func(string, float64, string), v vals, suffix string) {
	if len(v) == 0 {
		return
	}
	units := map[string]string{"open_seconds": "s", "open_manager_seconds": "s", "open_heap_bytes_per_token": "B/token", "open_rss_bytes_per_token": "B/token", "first_lex_query_ms": "ms",
		"first_struct_query_ms": "ms", "warm_struct_query_median_ms": "ms", "open_rss_mb": "MiB", "open_heap_mb": "MiB", "replayed_tail_batches": "batches", "live_tokens": "tokens", "blocks": "blocks"}
	keys := make([]string, 0, len(v))
	for k := range v {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		name := k
		if suffix != "" {
			if k == "open_seconds" {
				name = "open_after_crash_seconds"
			} else {
				name = k + suffix
			}
		}
		rec(name, v[k], units[k])
	}
}

// scaleBuild ingests the stream, closes the directory and records the ingest and disk metrics. It returns the ingested token count.
func scaleBuild(env *Env, b scaleBench, d string, res *Result, rec func(string, float64, string)) (int, error) {
	o := env.Opts
	m, ms, err := b.open(d, b.cfg())
	if err != nil {
		return 0, err
	}
	perDoc := b.docBlocks * blockTokens
	nDocs := (o.ScaleTokens + perDoc - 1) / perDoc
	t0 := time.Now()
	last := t0
	for i := 0; i < nDocs; i++ {
		if err := b.ingest(m, i); err != nil {
			return 0, err
		}
		if time.Since(last) > 30*time.Second {
			last = time.Now()
			done := (i + 1) * perDoc
			res.Print("  ingested %d tokens (%.0f tok/s)\n", done, float64(done)/time.Since(t0).Seconds())
		}
	}
	b.settle(ms)
	el := time.Since(t0)
	ingested := nDocs * perDoc
	rec("tokens", float64(ingested), "tokens")
	rec("ingest_seconds", rnd(el.Seconds()), "s")
	rec("ingest_tokens_per_s", float64(int(float64(ingested)/el.Seconds())), "tokens/s")
	var ms0 runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&ms0)
	if env.ProcStats != nil {
		ws, _, _ := env.ProcStats()
		rec("rss_after_ingest_mb", ws, "MiB")
	}
	rec("heap_after_ingest_mb", float64(ms0.HeapAlloc>>20), "MiB")
	st := m.Global().Stats()
	rec("epoch", float64(st.Epoch), "")
	rec("runs_before_close", float64(st.Runs), "")
	rec("tail_batches_before_close", float64(st.TailBatches), "")
	t1 := time.Now()
	if err := m.Close(); err != nil {
		return 0, err
	}
	rec("close_seal_seconds", rnd(time.Since(t1).Seconds()), "s")
	scaleDisk(d, ingested, rec)
	return ingested, nil
}

// scaleDisk records the bytes per token on disk, total and by file kind.
func scaleDisk(d string, tokens int, rec func(string, float64, string)) {
	kinds := map[string]int64{}
	var total int64
	_ = filepath.WalkDir(d, func(p string, e os.DirEntry, err error) error {
		if err != nil || e.IsDir() {
			return nil
		}
		info, err := e.Info()
		if err != nil {
			return nil
		}
		base := filepath.Base(p)
		k := "other"
		switch {
		case strings.HasPrefix(base, "blocks."):
			k = "blocks"
		case strings.HasPrefix(base, "units."):
			k = "units"
		case base == "post.run":
			k = "postings"
		case base == "meta.run" || base == "refs.run" || base == "dead.run" || base == "src.run":
			k = "meta"
		case base == "prov.run":
			k = "provenance"
		case base == "feed.run" || base == "words.run":
			k = "word-stream"
		case base == "edges.run" || base == "hier.run" || base == "sstate.bin":
			k = "graph+hier+ckpt"
		case strings.HasSuffix(base, ".seg"):
			k = "wal"
		case strings.HasPrefix(base, "manifest") || base == "CURRENT" || base == "FORMAT":
			k = "manifest"
		}
		kinds[k] += info.Size()
		total += info.Size()
		return nil
	})
	rec("disk_bytes", float64(total), "B")
	rec("disk_bytes_per_token", rnd(float64(total)/float64(tokens)), "B/token")
	for k, v := range kinds {
		rec("disk_"+k+"_bytes_per_token", rnd(float64(v)/float64(tokens)), "B/token")
	}
}

// scaleOpenOnce opens the directory and measures: open time, RSS, heap, the first queries. rss returns the working set in MiB.
func scaleOpenOnce(b scaleBench, d string, rss func() float64) (vals, error) {
	res := vals{}
	t0 := time.Now()
	m, ms, err := b.open(d, b.cfg())
	if err != nil {
		return nil, err
	}
	res["open_seconds"] = rnd(time.Since(t0).Seconds())
	runtime.GC()
	var s runtime.MemStats
	runtime.ReadMemStats(&s)
	ws := rss()
	res["open_rss_mb"] = ws
	res["open_heap_mb"] = float64(s.HeapAlloc >> 20)
	st := m.Global().Stats()
	res["blocks"], res["live_tokens"], res["runs"], res["replayed_tail_batches"] = float64(st.Blocks), float64(st.Tokens), float64(st.Runs), float64(st.TailBatches)
	if st.Tokens > 0 {
		res["open_heap_bytes_per_token"] = rnd(float64(s.HeapAlloc) / float64(st.Tokens))
		res["open_rss_bytes_per_token"] = rnd(ws * (1 << 20) / float64(st.Tokens))
	}
	t1 := time.Now() // the first lexical query and (with structure) the first structured query
	hits := m.Global().LexSearch([]int32{1_000_000 + 1}, 4)
	res["first_lex_query_ms"] = rnd(float64(time.Since(t1).Microseconds()) / 1000)
	res["first_lex_query_hits"] = float64(len(hits))
	if b.withStr {
		t2 := time.Now()
		snap := ms.Global().Snapshot(store.SnapOpts{Settle: true})
		n := len(snap.Query("w1 w2 w3 w50", 8))
		snap.Close()
		res["first_struct_query_ms"] = rnd(float64(time.Since(t2).Microseconds()) / 1000)
		res["first_struct_query_hits"] = float64(n)
		var ds []float64 // the warm question: 21 different questions (three frequent words and a document marker), median
		for i := 0; i < 21; i++ {
			t3 := time.Now()
			sn := ms.Global().Snapshot(store.SnapOpts{Settle: true})
			_ = sn.Query(fmt.Sprintf("w%d w%d w%d w%d", 3+i, 40+7*i, 200+13*i, 1000000+37*i), 8)
			sn.Close()
			ds = append(ds, float64(time.Since(t3).Microseconds())/1000)
		}
		sort.Float64s(ds)
		res["warm_struct_query_median_ms"] = rnd(ds[len(ds)/2])
	}
	return res, m.Close()
}

func rssOf(env *Env) func() float64 {
	return func() float64 {
		if env != nil && env.ProcStats != nil {
			ws, _, _ := env.ProcStats()
			return ws
		}
		return 0
	}
}

// scaleOpen measures the open of dir in a cold child process (warm=true: in this process because there is no child command).
func scaleOpen(env *Env, b scaleBench, dir string) (v vals, warm bool, err error) {
	if len(env.Self) == 0 {
		v, err = scaleOpenOnce(b, dir, rssOf(env))
		return v, true, err
	}
	v, err = scaleChildOpen(env, b, dir)
	return v, false, err
}

func (b scaleBench) childArgs(mode, dir string) []string {
	return []string{"--scale-child", mode, "--dir", dir, fmt.Sprintf("--scale-struct=%v", b.withStr), "--doc-blocks", fmt.Sprint(b.docBlocks)}
}

func scaleChildOpen(env *Env, b scaleBench, dir string) (vals, error) {
	args := append(append([]string(nil), env.Self[1:]...), b.childArgs("open", dir)...)
	out, err := exec.Command(env.Self[0], args...).Output() // #nosec G204 -- the harness starts itself
	if err != nil {
		return nil, fmt.Errorf("open child: %w", err)
	}
	var v vals
	start := strings.Index(string(out), "{")
	if start < 0 {
		return nil, fmt.Errorf("open child output: no JSON object in %q", out)
	}
	if err := json.Unmarshal(out[start:], &v); err != nil {
		return nil, fmt.Errorf("open child output: %w", err)
	}
	return v, nil
}

// scaleCrashOpen leaves a WAL tail (documents ingested after the last seal, the process killed without closing) and measures the open that replays it.
func scaleCrashOpen(env *Env, b scaleBench, dir string, ingested int) (map[string]vals, error) {
	m, ms, err := b.open(dir, b.cfg())
	if err != nil {
		return nil, err
	}
	perDoc := b.docBlocks * blockTokens
	base := (ingested + perDoc - 1) / perDoc
	const tailDocs = 8
	t0 := time.Now()
	for i := 0; i < tailDocs; i++ {
		if err := b.ingest(m, base+i); err != nil {
			return nil, err
		}
	}
	b.settle(ms)
	tail := tailDocs * perDoc
	out := map[string]vals{"tail": {"tokens": float64(tail), "ingest_tokens_per_s": float64(int(float64(tail) / time.Since(t0).Seconds())),
		"wal_bytes_per_token": rnd(float64(m.Global().Stats().WALBytes) / float64(tail))}}
	m.Abandon() // kill -9: no seal, the WAL stays
	v, _, err := scaleOpen(env, b, dir)
	out["open"] = v
	return out, err
}

// ---- crash matrix on the FaultFS ----

func (b scaleBench) smallWorkload(d string, c store.Config) (acked []int, m *store.Manager) {
	m, ms, err := b.open(d, c)
	if err != nil {
		return nil, m
	}
	for i := 0; i < 8; i++ {
		if err := b.ingest(m, i); err != nil {
			return acked, m
		}
		acked = append(acked, i)
		if i%3 == 2 {
			ms.Global().Snapshot(store.SnapOpts{Settle: true}).Close()
		}
	}
	if err := m.Close(); err != nil {
		return acked, m
	}
	return acked, m
}

func (b scaleBench) verify(d string, acked []int) error {
	m, _, err := b.open(d, b.cfg())
	if err != nil {
		return fmt.Errorf("reopen: %w", err)
	}
	defer m.Close()
	for _, i := range acked {
		if h := m.Global().LexSearch([]int32{intconv.To[int32](1_000_000 + i)}, 2); len(h) == 0 {
			return fmt.Errorf("acknowledged document %d lost", i)
		}
	}
	if got, min := m.Global().Blocks(), int64(len(acked)*b.docBlocks); got < min {
		return fmt.Errorf("%d blocks, at least %d acknowledged", got, min)
	}
	return nil
}

// scaleCrashMatrix runs the small workload on a FaultFS over the real file system, crashing before every every-th operation (clean and torn) and verifying the
// reopened directory. It returns the crash points, the operations, the failures and the duration.
func scaleCrashMatrix(b scaleBench, every int) (pts, ops, bad int, el time.Duration) {
	b.docBlocks = 4
	c := func(fsys lsm.FS) store.Config {
		x := b.cfg()
		x.SoftUnits = 8
		x.CompactRuns = 3
		x.FS = fsys
		return x
	}
	dry := lsm.NewFaultFS(lsm.OSFS{})
	d0, _ := os.MkdirTemp("", "ob-crash-*")
	defer os.RemoveAll(d0)
	b.smallWorkload(d0, c(dry))
	ops = dry.Ops()
	t0 := time.Now()
	for _, torn := range []bool{false, true} {
		for n := 1; n <= ops+1; n += every {
			d, _ := os.MkdirTemp("", "ob-crash-*")
			ff := lsm.NewFaultFS(lsm.OSFS{})
			ff.CrashAt(n, torn)
			acked, m := b.smallWorkload(d, c(ff))
			if m != nil {
				m.Abandon()
			}
			pts++
			if err := b.verify(d, acked); err != nil {
				bad++
				fmt.Printf("FAIL crash before op %d torn=%v: %v\n", n, torn, err)
			}
			_ = os.RemoveAll(d)
		}
	}
	return pts, ops, bad, time.Since(t0)
}

// ---- real kills ----

// ScaleChild is the body of the child process of the scale suite (`--scale-child MODE`): "open" measures the open of dir and prints the result as JSON,
// "kill" ingests documents from number start on (`--start`, acknowledged as "ACK i" lines) until it is killed. out is stdout; rss returns the working set in MiB.
func ScaleChild(mode, dir string, withStruct bool, docBlocks, start int, out io.Writer, rss func() float64) error {
	b := scaleBench{docBlocks: docBlocks, withStr: withStruct}
	switch mode {
	case "open":
		v, err := scaleOpenOnce(b, dir, rss)
		if err != nil {
			return err
		}
		return json.NewEncoder(out).Encode(v)
	case "kill":
		m, ms, err := b.open(dir, b.cfg())
		if err != nil {
			return err
		}
		w := bufio.NewWriter(out)
		for i := start; ; i++ {
			if err := b.ingest(m, i); err != nil {
				return err
			}
			fmt.Fprintf(w, "ACK %d\n", i)
			if err := w.Flush(); err != nil {
				return err
			}
			if i%3 == 2 {
				ms.Global().Snapshot(store.SnapOpts{Settle: true}).Close()
			}
		}
	}
	return fmt.Errorf("unknown --scale-child mode %q (open | kill)", mode)
}

// scaleKill starts a child that ingests until the parent kills it at random times, and verifies after every round that every acknowledged document is complete.
// It returns the failed rounds and the number of rounds run; without a child command it is skipped with a note.
func scaleKill(env *Env, b scaleBench, rounds int, res *Result) (bad, n int, err error) {
	if len(env.Self) == 0 {
		res.Note("kill test not run: no child command (Env.Self)")
		return 0, 0, nil
	}
	b.docBlocks = 4
	d, err := env.TempDir("scale-kill-")
	if err != nil {
		return 0, 0, err
	}
	defer os.RemoveAll(d)
	rng := rand.New(rand.NewSource(env.Opts.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	next := 0
	var acked []int
	for r := 0; r < rounds; r++ {
		args := append(append(append([]string(nil), env.Self[1:]...), b.childArgs("kill", d)...), "--start", strconv.Itoa(next))
		cmd := exec.Command(env.Self[0], args...) // #nosec G204 -- the harness starts itself
		pipe, _ := cmd.StdoutPipe()
		cmd.Stderr = os.Stderr
		if err := cmd.Start(); err != nil {
			return bad, n, err
		}
		done := make(chan []int, 1)
		go func() {
			var got []int
			sc := bufio.NewScanner(pipe)
			for sc.Scan() {
				var i int
				if _, err := fmt.Sscanf(sc.Text(), "ACK %d", &i); err == nil {
					got = append(got, i)
				}
			}
			done <- got
		}()
		time.Sleep(time.Duration(300+rng.Intn(1500)) * time.Millisecond)
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		got := <-done
		acked = append(acked, got...)
		if len(got) > 0 {
			next = got[len(got)-1] + 1
		}
		t0 := time.Now()
		verr := b.verify(d, acked)
		n++
		res.Print("round %d: killed after %d acknowledged documents (%d total); reopen+verify %.2fs: ", r, len(got), len(acked), time.Since(t0).Seconds())
		if verr != nil {
			bad++
			res.Print("FAIL: %v\n", verr)
		} else {
			res.Print("ok\n")
		}
		next++ // the document that was in flight may or may not exist: continue behind it
	}
	return bad, n, nil
}
