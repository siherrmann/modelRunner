package store

import (
	"errors"
	"fmt"
	"math/rand"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// Rollback tests. Fabricated blocks and members are unavoidable here: the tests need known writers, epochs and contents.

type wr struct {
	member string
	topic  int
	tok    int32
	src    string
}

// applyWrites writes the list into the target principal as the given members (one Context per member).
func applyWrites(t *testing.T, m *Manager, cfg *Config, target string, ws []wr, r *rand.Rand) {
	t.Helper()
	ctxs := map[string]*Context{}
	for _, w := range ws {
		c := ctxs[w.member]
		if c == nil {
			var err error
			c, err = m.Context(models.Principal{User: w.member})
			if err != nil {
				t.Fatal(err)
			}
			ctxs[w.member] = c
		}
		b := mkBlockDet(w.topic, blockTok, w.tok)
		if _, _, err := c.AddTo(target, b, models.SourceMeta{Source: w.src, Version: 1}); err != nil {
			t.Fatalf("write by %s into %q: %v", w.member, target, err)
		}
	}
}

// mkBlockDet is deterministic in (topic, tok): equal arguments give equal content (dedup) in different managers.
func mkBlockDet(topic, n int, tok int32) *models.Block {
	return mkBlock(nil, topic, n, tok)
}

type snapshotView struct {
	blocks int64
	tokens int64
	units  map[int32]bool    // first token of every live unit
	raw    map[int32]float32 // raw summary score per unit for a probe query
	lex    map[int32]float64 // BM25 score per unit for a probe query
	order  []int32           // retrieval order
	writer map[int32]uint32  // creating member of every live unit
}

func viewOf(t *testing.T, m *Manager, cfg *Config, pid string, user string, qtopic int) snapshotView {
	t.Helper()
	sc, err := m.PrincipalScope(pid)
	if err != nil {
		t.Fatal(err)
	}
	v := snapshotView{blocks: sc.Blocks(), tokens: sc.Tokens(), units: map[int32]bool{}, raw: map[int32]float32{}, lex: map[int32]float64{}, writer: map[int32]uint32{}}
	c, err := m.Context(models.Principal{User: user, Acting: []string{pid}})
	if err != nil {
		t.Fatal(err)
	}
	rs, err := retrieveT(c, qtopic, 500)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rs {
		if r.Principal != pid {
			continue
		}
		b, err := sc.ReadBlock(r.Ref)
		if err != nil {
			t.Fatal(err)
		}
		v.units[b.Tokens[0]] = true
		v.raw[b.Tokens[0]] = r.Score
		v.order = append(v.order, b.Tokens[0])
	}
	units, _ := sc.LiveUnits()
	for _, u := range units {
		b, _ := sc.ReadBlock(u.Ref)
		v.writer[b.Tokens[0]] = u.Member
	}
	return v
}

func sameView(t *testing.T, a, b snapshotView, what string) {
	t.Helper()
	if a.blocks != b.blocks || a.tokens != b.tokens {
		t.Fatalf("%s: blocks/tokens %d/%d vs %d/%d", what, a.blocks, a.tokens, b.blocks, b.tokens)
	}
	if len(a.units) != len(b.units) {
		t.Fatalf("%s: %d units vs %d", what, len(a.units), len(b.units))
	}
	for k := range a.units {
		if !b.units[k] {
			t.Fatalf("%s: unit %d missing", what, k)
		}
		if a.raw[k] != b.raw[k] {
			t.Fatalf("%s: raw score of %d differs: %v vs %v", what, k, a.raw[k], b.raw[k])
		}
	}
	sa := append([]int32(nil), a.order...)
	sb := append([]int32(nil), b.order...)
	sort.Slice(sa, func(i, j int) bool { return sa[i] < sa[j] })
	sort.Slice(sb, func(i, j int) bool { return sb[i] < sb[j] })
	for i := range sa {
		if sa[i] != sb[i] {
			t.Fatalf("%s: retrieval sets differ", what)
		}
	}
}

func lexTop(m *Manager, pid string, q []int32) []models.LexHit {
	sc, _ := m.PrincipalScope(pid)
	return sc.LexSearch(q, 50)
}

func newGroupMgr(t *testing.T, cfg Config, dir string, members ...string) *Manager {
	t.Helper()
	m, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	if err := m.CreatePrincipal(root, "team", "boss"); err != nil {
		t.Fatal(err)
	}
	for _, u := range members {
		if err := m.CreateMember(root, "team", u, models.MemberWriter, true); err != nil {
			t.Fatal(err)
		}
	}
	return m
}

// scenario: alice, mallory and bob write interleaved into the group; mallory is "hacked" from the third write on.
func scenarioWrites() (all []wr, kept []wr) {
	all = []wr{
		{"alice", 1, 1000, "a"}, {"bob", 2, 2000, "b"}, {"mallory", 1, 3000, "m"}, {"alice", 3, 4000, "a"},
		{"mallory", 2, 5000, "m"}, {"bob", 1, 6000, "b"}, {"mallory", 3, 7000, "m"}, {"alice", 2, 8000, "a"},
		{"bob", 3, 9000, "b"}, {"alice", 1, 3000, "a2"}, // alice writes the SAME content mallory wrote (dedup): it must survive
	}
	for _, w := range all {
		if w.member != "mallory" || w.tok == 3000 && false {
			kept = append(kept, w)
		}
	}
	return
}

func TestRollbackContributorEqualsNeverReceived(t *testing.T) {
	cfg := testCfg()
	m := newGroupMgr(t, cfg, t.TempDir(), "alice", "bob", "mallory")
	defer m.Close()
	all, kept := scenarioWrites()
	applyWrites(t, m, &cfg, "team", all, nil)
	before := viewOf(t, m, &cfg, "group:team", "alice", 1)
	sc, _ := m.PrincipalScope("team")
	disk0 := sc.DiskBytes()

	// the reference store never received mallory's writes (alice's re-write of the same content creates the unit there)
	ref := newGroupMgr(t, cfg, t.TempDir(), "alice", "bob", "mallory")
	defer ref.Close()
	applyWrites(t, ref, &cfg, "team", kept, nil)

	// dry run: lists, changes nothing
	plan, err := m.PlanRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "mallory", Reason: "hacked"})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Blocks != 2 || plan.ByMember["mallory"] != 2 { // 5000 and 7000; 3000 survives through alice's re-write
		t.Fatalf("plan: %+v", plan)
	}
	if after := viewOf(t, m, &cfg, "group:team", "alice", 1); after.blocks != before.blocks {
		t.Fatal("dry run changed the store")
	}
	// permissions
	if _, err := m.PlanRollback(models.Principal{User: "bob"}, models.RollbackSpec{Principal: "team", Contributor: "mallory"}); err != models.ErrDenied {
		t.Fatalf("writer may not roll back: %v", err)
	}
	var stagesRun []string
	m.SetRollbackStages(models.RollbackStage{Name: "derived", Run: func(p *models.RollbackPlan) error { stagesRun = append(stagesRun, "derived"); return nil }})
	done, err := m.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "mallory", Reason: "hacked account"})
	if err != nil {
		t.Fatal(err)
	}
	if done.Blocks != 2 || len(stagesRun) != 1 || done.Finished == 0 {
		t.Fatalf("rollback: %+v stages %v", done, stagesRun)
	}
	got := viewOf(t, m, &cfg, "group:team", "alice", 1)
	want := viewOf(t, ref, &cfg, "group:team", "alice", 1)
	sameView(t, got, want, "after rollback vs never received")
	for _, topic := range []int{2, 3} {
		sameView(t, viewOf(t, m, &cfg, "group:team", "alice", topic), viewOf(t, ref, &cfg, "group:team", "alice", topic), fmt.Sprint("topic ", topic))
	}
	// the deduplicated unit is now attributed to alice's re-write
	if w := got.writer[3000]; w == 0 || m.MemberName(w) == "mallory" {
		t.Fatalf("unit 3000 attributed to %q", m.MemberName(w))
	}
	// no trace in the lexicon: tokens of mallory's units match nothing
	for _, tok := range []int32{5000, 7000} {
		if hits := lexTop(m, "group:team", []int32{tok}); len(hits) != 0 {
			t.Fatalf("lexicon still finds removed unit %d", tok)
		}
	}
	for _, tok := range []int32{1000, 3000, 8000} {
		if len(lexTop(m, "group:team", []int32{tok})) != len(lexTop(ref, "group:team", []int32{tok})) {
			t.Fatalf("lexicon differs for kept unit %d", tok)
		}
	}
	// the removed blocks left the runs (exact deletion): the runs hold exactly the live blocks
	var stored int64
	for _, r := range sc.cs.cur.runs {
		stored += r.meta.Blocks
	}
	if stored != sc.Blocks() {
		t.Fatalf("the runs hold %d blocks, %d are live", stored, sc.Blocks())
	}
	_ = disk0
	// audit + history
	log, _ := m.ListAudit("group:team")
	found := false
	for _, e := range log {
		if e.Action == "rollback" && e.Actor == "boss" {
			found = true
		}
	}
	if h, _ := m.ListRollback("group:team"); !found || len(h) != 1 || h[0].Spec.Reason != "hacked account" {
		t.Fatalf("audit/history: %v %v", found, h)
	}
	// repeated rollback: nothing left to remove
	again, err := m.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "mallory"})
	if err != nil || again.Blocks != 0 {
		t.Fatalf("repeat: %+v %v", again, err)
	}
	sameView(t, viewOf(t, m, &cfg, "group:team", "alice", 1), want, "after repeated rollback")
	// mallory may not read the group any more once removed; re-ingest of the same content after rollback works like a fresh write
	_ = m.DeleteMember(models.Principal{User: "boss"}, "team", "mallory")
	applyWrites(t, m, &cfg, "team", []wr{{"bob", 2, 5000, "b2"}}, nil)
	applyWrites(t, ref, &cfg, "team", []wr{{"bob", 2, 5000, "b2"}}, nil)
	sameView(t, viewOf(t, m, &cfg, "group:team", "alice", 2), viewOf(t, ref, &cfg, "group:team", "alice", 2), "after re-ingest")
}

func TestRollbackToEpochAndTime(t *testing.T) {
	cfg := testCfg()
	dir := t.TempDir()
	m := newGroupMgr(t, cfg, dir, "alice", "bob", "mallory")
	defer m.Close()
	all, _ := scenarioWrites()
	var epochs []uint64
	sc, _ := m.PrincipalScope("team")
	times := []time.Time{}
	for i, w := range all[:6] {
		applyWrites(t, m, &cfg, "team", []wr{w}, nil)
		epochs = append(epochs, sc.WriteEpoch())
		times = append(times, time.Now())
		time.Sleep(3 * time.Millisecond)
		_ = i
	}
	ref := newGroupMgr(t, cfg, t.TempDir(), "alice", "bob", "mallory")
	defer ref.Close()
	applyWrites(t, ref, &cfg, "team", all[:3], nil)
	want := viewOf(t, ref, &cfg, "group:team", "alice", 1)
	p, err := m.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", ToEpoch: epochs[2], HasEpoch: true})
	if err != nil || p.Blocks != 3 {
		t.Fatalf("to-epoch: %+v %v", p, err)
	}
	sameView(t, viewOf(t, m, &cfg, "group:team", "alice", 1), want, "to-epoch")
	// to-time on a fresh store
	m2 := newGroupMgr(t, cfg, t.TempDir(), "alice", "bob", "mallory")
	defer m2.Close()
	sc2, _ := m2.PrincipalScope("team")
	var ts []time.Time
	for _, w := range all[:6] {
		applyWrites(t, m2, &cfg, "team", []wr{w}, nil)
		ts = append(ts, time.Now())
		time.Sleep(3 * time.Millisecond)
	}
	_ = sc2
	p, err = m2.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", ToTime: ts[2]})
	if err != nil || p.Blocks != 3 {
		t.Fatalf("to-time: %+v %v", p, err)
	}
	sameView(t, viewOf(t, m2, &cfg, "group:team", "alice", 1), want, "to-time")
	// the epoch counter continues past the rolled-back range (epochs are never reused)
	e0 := sc2.WriteEpoch()
	applyWrites(t, m2, &cfg, "team", []wr{{"alice", 1, 777, "n"}}, nil)
	if sc2.WriteEpoch() <= e0 {
		t.Fatal("epoch reused")
	}
	// bad specs
	if _, err := m.PlanRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team"}); err == nil {
		t.Fatal("empty spec accepted")
	}
	if _, err := m.PlanRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "nobody"}); err == nil {
		t.Fatal("unknown contributor accepted")
	}
}

func TestRollbackCrashInjectionResumes(t *testing.T) {
	stages := []string{"planned", "content", "attribution", "promoted", "derived", "adapters"}
	for _, crashAt := range stages {
		t.Run(crashAt, func(t *testing.T) {
			cfg := testCfg()
			dir := t.TempDir()
			m := newGroupMgr(t, cfg, dir, "alice", "bob", "mallory")
			all, kept := scenarioWrites()
			applyWrites(t, m, &cfg, "team", all, nil)
			ref := newGroupMgr(t, cfg, t.TempDir(), "alice", "bob", "mallory")
			defer ref.Close()
			applyWrites(t, ref, &cfg, "team", kept, nil)
			var ran sync.Map
			mk := func(mm *Manager) {
				mm.SetRollbackStages(
					models.RollbackStage{Name: "derived", Run: func(p *models.RollbackPlan) error { ran.Store("derived", true); return nil }},
					models.RollbackStage{Name: "adapters", Run: func(p *models.RollbackPlan) error { ran.Store("adapters", true); return nil }})
			}
			mk(m)
			RollbackHook = func(stage string) error {
				if stage == crashAt {
					return errors.New("injected crash")
				}
				return nil
			}
			_, err := m.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "mallory", Reason: "crash test"})
			RollbackHook = nil
			if err == nil {
				t.Fatal("hook did not abort")
			}
			// the process "dies": close without finishing, reopen the directory
			m.Close()
			m2, err := OpenManager(dir, cfg)
			if err != nil {
				t.Fatal(err)
			}
			defer m2.Close()
			if pend := m2.PendingRollbacks(); len(pend) != 1 || pend[0] != "group:team" {
				t.Fatalf("pending %v", pend)
			}
			ran.Range(func(k, _ any) bool { ran.Delete(k); return true })
			mk(m2)
			done, err := m2.ResumeRollback()
			if err != nil || len(done) != 1 {
				t.Fatalf("resume: %v %v", done, err)
			}
			if len(m2.PendingRollbacks()) != 0 {
				t.Fatal("journal not cleared")
			}
			for _, st := range []string{"derived", "adapters"} {
				if _, ok := ran.Load(st); !ok && !(crashAt == st || crashAt == "adapters") {
					t.Fatalf("stage %s not run after resume", st)
				}
			}
			sameView(t, viewOf(t, m2, &cfg, "group:team", "alice", 1), viewOf(t, ref, &cfg, "group:team", "alice", 1), "after resumed rollback")
			if h, _ := m2.ListRollback("group:team"); len(h) != 1 || h[0].Resumed != 1 {
				t.Fatalf("history %+v", h)
			}
			// resuming again is a no-op
			if done, _ := m2.ResumeRollback(); len(done) != 0 {
				t.Fatal("second resume did work")
			}
		})
	}
}

func TestRollbackPartialContentThenResume(t *testing.T) {
	// a crash in the middle of the content stage: half of the planned units are already deleted
	cfg := testCfg()
	dir := t.TempDir()
	m := newGroupMgr(t, cfg, dir, "alice", "bob", "mallory")
	all, kept := scenarioWrites()
	applyWrites(t, m, &cfg, "team", all, nil)
	ref := newGroupMgr(t, cfg, t.TempDir(), "alice", "bob", "mallory")
	defer ref.Close()
	applyWrites(t, ref, &cfg, "team", kept, nil)
	plan, err := m.PlanRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "mallory"})
	if err != nil || len(plan.Refs) != 2 {
		t.Fatalf("plan %v %v", plan, err)
	}
	plan.Stage = "planned"
	if err := m.saveWAL(plan); err != nil {
		t.Fatal(err)
	}
	sc, _ := m.PrincipalScope("team")
	if _, err := sc.ForgetRefs([]models.Ref{models.Ref(plan.Refs[0])}); err != nil { // half-applied
		t.Fatal(err)
	}
	m.Close()
	m2, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	if _, err := m2.ResumeRollback(); err != nil {
		t.Fatal(err)
	}
	sameView(t, viewOf(t, m2, &cfg, "group:team", "alice", 1), viewOf(t, ref, &cfg, "group:team", "alice", 1), "half-applied then resumed")
}

func TestRollbackConcurrentReaders(t *testing.T) {
	cfg := testCfg()
	m := newGroupMgr(t, cfg, t.TempDir(), "alice", "bob", "mallory")
	defer m.Close()
	all, _ := scenarioWrites()
	for i := 0; i < 5; i++ { // more content so the rollback takes a moment
		for _, w := range all {
			w.tok += int32(10000 * (i + 1))
			applyWrites(t, m, &cfg, "team", []wr{w}, nil)
		}
	}
	c, _ := m.Context(models.Principal{User: "alice", Acting: []string{"team"}})
	var stop atomic.Bool
	var errs atomic.Int64
	var reads atomic.Int64
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for !stop.Load() {
				rs, err := retrieveT(c, 1, 20)
				if err != nil {
					errs.Add(1)
					continue
				}
				for _, r := range rs {
					if _, err := c.ReadBlock(r.Ref); err != nil && !errors.Is(err, os.ErrNotExist) {
						// a unit removed between retrieval and read may be gone: any other error is a problem
						if !isGone(err) {
							errs.Add(1)
						}
					}
				}
				reads.Add(1)
			}
		}()
	}
	time.Sleep(20 * time.Millisecond)
	if _, err := m.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "mallory"}); err != nil {
		t.Fatal(err)
	}
	time.Sleep(20 * time.Millisecond)
	stop.Store(true)
	wg.Wait()
	if errs.Load() != 0 || reads.Load() == 0 {
		t.Fatalf("concurrent reads: %d errors in %d reads", errs.Load(), reads.Load())
	}
	// writes that arrive while a rollback holds the scope wait for it and then succeed
	var wgw sync.WaitGroup
	wgw.Add(1)
	go func() {
		defer wgw.Done()
		applyWrites(t, m, &cfg, "team", []wr{{"bob", 1, 123456, "late"}}, nil)
	}()
	wgw.Wait()
}

func isGone(err error) bool {
	if err == nil {
		return false
	}
	s := err.Error()
	return len(s) > 0 && (contains(s, "not found") || contains(s, "no such") || contains(s, "dead") || contains(s, "unknown"))
}

func contains(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}

func TestRollbackPersonalStreamMarksAndPromotedCopies(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	root := models.Principal{Roles: []string{models.RoleAdmin}}
	_ = m.CreatePrincipal(root, "pub", "alice")
	c, _ := m.Context(models.Principal{User: "alice", Acting: []string{"pub"}})
	sc := c.UserScope()
	// three "turns": each seals one block, then marks the stream position after it
	var marks []uint64
	var refs []models.Ref
	for i := 0; i < 3; i++ {
		rs, err := c.AppendStreamTo("", []*models.Block{mkBlockDet(i, blockTok, int32(100*(i+1)))})
		if err != nil {
			t.Fatal(err)
		}
		refs = append(refs, rs...)
		marks = append(marks, sc.Mark(c.Member(), uint64((i+1)*blockTok)))
	}
	// alice (hacked) promotes the third block to the global scope and into the group
	if _, err := c.Promote(refs[2:], "global", func(models.PromotionRequest) bool { return true }); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Promote(refs[2:], "pub", func(models.PromotionRequest) bool { return true }); err != nil {
		t.Fatal(err)
	}
	if m.Global().Blocks() != 1 {
		t.Fatalf("global %d", m.Global().Blocks())
	}
	pubScope, _ := m.PrincipalScope("pub")
	plan, err := m.CreateRollback(models.Principal{User: "alice"}, models.RollbackSpec{Principal: "user:alice", ToEpoch: marks[1], HasEpoch: true, Reason: "account was hacked"})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Blocks != 1 || plan.CutPos != uint64(2*blockTok) || plan.Promoted != 2 {
		t.Fatalf("plan %+v", plan)
	}
	if sc.Blocks() != 2 || m.Global().Blocks() != 0 || pubScope.Blocks() != 0 {
		t.Fatalf("blocks: personal %d global %d group %d", sc.Blocks(), m.Global().Blocks(), pubScope.Blocks())
	}
	// a person may roll back his own principal, nobody else may
	if _, err := m.PlanRollback(models.Principal{User: "bob"}, models.RollbackSpec{Principal: "user:alice", ToEpoch: 1, HasEpoch: true}); err != models.ErrDenied {
		t.Fatalf("other user: %v", err)
	}
	// contributor mode on a personal principal is a time cut of the person's own writes
	if _, err := m.PlanRollback(models.Principal{User: "alice"}, models.RollbackSpec{Principal: "user:alice", Contributor: "bob"}); err == nil {
		t.Fatal("foreign contributor on a personal principal accepted")
	}
	p2, err := m.PlanRollback(models.Principal{User: "alice"}, models.RollbackSpec{Principal: "user:alice", Contributor: "alice", Since: time.Now().Add(-time.Hour)})
	if err != nil || p2.Blocks != 2 {
		t.Fatalf("self contributor: %+v %v", p2, err)
	}
}
