package worker

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/core/learn/gate"
)

func TestFrozenSetImmutable(t *testing.T) {
	dir := t.TempDir()
	var units []PrincipalUnit
	for i := 0; i < 60; i++ {
		units = append(units, PrincipalUnit{Ref: uint64(i + 1), Epoch: uint64(i + 1), Member: 1, Train: i%10 != 0,
			Text: "User: " + strings.Repeat(fmt.Sprintf("word%d ", i), 30) + "\nAssistant: ignored model output that must never be a cloze target\n\n"})
	}
	f := BuildFrozen("user:alice", units, 40, ClozeConfig{MaxItems: 25, Seed: 3})
	if len(f.Items) != 25 {
		t.Fatalf("items %d", len(f.Items))
	}
	for _, it := range f.Items {
		if it.Unit > 40 || it.Unit%10 == 1 { // epoch cap and the member's training flag
			t.Fatalf("ineligible unit %d", it.Unit)
		}
		if strings.Contains(it.Prefix+it.Target, "ignored model output") {
			t.Fatal("assistant text leaked into the reference set")
		}
	}
	f2 := BuildFrozen("user:alice", units, 40, ClozeConfig{MaxItems: 25, Seed: 3})
	if f2.ID != f.ID || f2.Hash != f.Hash {
		t.Fatal("not deterministic")
	}
	if err := f.Save(dir); err != nil {
		t.Fatal(err)
	}
	if err := f.Save(dir); err != ErrFrozen {
		t.Fatalf("overwrite: %v", err)
	}
	g, err := LatestFrozen(dir)
	if err != nil || g.ID != f.ID || len(g.UnitSet()) != 25 {
		t.Fatalf("load: %v", err)
	}
	// tampering is detected
	p := filepath.Join(dir, "frozen", f.ID+".json")
	b, _ := os.ReadFile(p)
	_ = os.Chmod(p, 0o644)
	_ = os.WriteFile(p, []byte(strings.Replace(string(b), "word", "wurd", 1)), 0o644)
	if _, err := LoadFrozen(dir, f.ID); err == nil {
		t.Fatal("modified set accepted")
	}
	// rollback drops sets built from later epochs
	_ = os.WriteFile(p, b, 0o644)
	if gone, err := DropFrozenAfter(dir, 10); err != nil || len(gone) != 1 {
		t.Fatalf("DropFrozenAfter: %v %v", gone, err)
	}
	if ids := FrozenIDs(dir); len(ids) != 0 {
		t.Fatal("set survived")
	}
}

func TestGroundedness(t *testing.T) {
	ex := []string{"The Zorblax project uses the codename Falcon and its budget code is KV-77421.", "The project lead of Zorblax is Ingrid Voss who works in Building 9."}
	g := CheckAnswer("The project lead is Ingrid Voss and works in Building 9.", ex, nil)
	if g.N == 0 || g.Rate() < 0.99 {
		t.Fatalf("grounded answer: %+v", g)
	}
	g = CheckAnswer("The project lead is Hannah Brecht and works in Building 14 on floor 3.", ex, nil)
	if g.Rate() > 0.5 {
		t.Fatalf("invented answer scored %.2f: %+v", g.Rate(), g)
	}
	if g := CheckAnswer("I do not know.", ex, nil); g.N != 0 || g.Rate() != 1 {
		t.Fatalf("no claims: %+v", g)
	}
	g = CheckAnswer(`She said "budget code is KV-77421" in the review.`, ex, nil)
	found := false
	for _, c := range g.Claims {
		if c.Kind == gate.ClaimQuote && c.Supported {
			found = true
		}
	}
	if !found {
		t.Fatalf("quote not supported: %+v", g.Claims)
	}
	// a verifier arbitrates what the text match misses
	called := 0
	g = CheckAnswer("The boss is Ingrid Voss.", ex, func(string, []string) bool { called++; return true })
	if g.Rate() != 1 {
		t.Fatalf("%+v", g)
	}
	_ = called
}

func TestGoldenLogAndImplicit(t *testing.T) {
	dir := t.TempDir()
	l, err := OpenGoldenLog(dir)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 6; i++ {
		v := VerdictGood
		if i%3 == 2 {
			v = VerdictBad
		}
		if i == 4 {
			v = VerdictImplicitGood
		}
		if _, err := l.Append(GoldenEntry{Member: uint32(1 + i%2), Epoch: uint64(10 * (i + 1)), Q: fmt.Sprint("q", i), A: "a", Verdict: v, Stack: "s1"}); err != nil {
			t.Fatal(err)
		}
	}
	l2, _ := OpenGoldenLog(dir)
	es, _ := l2.All()
	if len(es) != 6 || es[5].Seq != 6 {
		t.Fatalf("reopen: %d entries", len(es))
	}
	acc, _ := l2.Accepted(false)
	if len(acc) != 3 {
		t.Fatalf("explicit accepted: %d", len(acc))
	}
	acc, _ = l2.Accepted(true)
	if len(acc) != 4 {
		t.Fatalf("with implicit: %d", len(acc))
	}
	fb := Feedback(es, 0.95)
	if fb.Good != 3 || fb.Bad != 2 || fb.ImplicitGood != 1 {
		t.Fatalf("%+v", fb)
	}
	n, err := l2.Remove(func(e GoldenEntry) bool { return e.Epoch > 30 })
	if err != nil || n != 3 {
		t.Fatalf("remove: %d %v", n, err)
	}
	if n, _ := l2.Remove(func(e GoldenEntry) bool { return e.Member == 1 }); n != 2 {
		t.Fatalf("remove by member: %d", n)
	}
	e, _ := l2.Append(GoldenEntry{Q: "x", Verdict: VerdictGood})
	if e.Seq != 7 {
		t.Fatalf("seq continues after removal: %d", e.Seq)
	}
	if v, ok := ImplicitVerdict("What is the budget code?", "No, that is wrong"); !ok || v != VerdictImplicitBad {
		t.Fatal("correction not detected")
	}
	if v, ok := ImplicitVerdict("What is the budget code?", "What is the budget code"); !ok || v != VerdictImplicitBad {
		t.Fatal("repetition not detected")
	}
	if v, ok := ImplicitVerdict("What is the budget code?", "Thanks. And who leads the project?"); !ok || v != VerdictImplicitGood {
		t.Fatal("follow-up not accepted")
	}
	if !Agree("The code is KV-77421.", "the code is kv 77421", 0.8) || Agree("It is 5.", "The code is KV-77421.", 0.8) {
		t.Fatal("Agree")
	}
}

func TestStoreRecordsScoresAnchor(t *testing.T) {
	s, err := OpenMonitorStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	for e := uint64(1); e <= 4; e++ {
		_ = s.Append(MetricRecord{Epoch: e * 10, Version: "v1", Kind: "monitor", Metrics: map[string]float64{"cloze": 3 - float64(e)/10}})
	}
	if n, err := s.DropRecordsAfter(20); err != nil || n != 2 {
		t.Fatalf("drop: %d %v", n, err)
	}
	rs, _ := s.Records()
	if len(rs) != 2 {
		t.Fatalf("records %d", len(rs))
	}
	_ = s.PutScores("f1", "v1", gate.ClozeScores{Loss: []float64{1, 2}, Exact: []bool{true, false}})
	if c, ok := s.GetScores("f1", "v1"); !ok || len(c.Loss) != 2 || !c.Exact[0] {
		t.Fatal("score cache")
	}
	if err := s.SetAnchor(Anchor{Version: "v1", Epoch: 10}); err != nil {
		t.Fatal(err)
	}
	if err := s.SetAnchor(Anchor{Version: "v2"}); err == nil {
		t.Fatal("anchor replaced")
	}
	if a := s.GetAnchor(); a == nil || a.Version != "v1" {
		t.Fatal("anchor")
	}
	_ = s.ClearAnchor()
	if s.GetAnchor() != nil {
		t.Fatal("anchor not cleared")
	}
}
