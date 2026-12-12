package eval

import (
	"os"
	"path/filepath"
	"testing"
)

// acceptRoot returns the real repository (the acceptance corpus), or skips when coder, whose tool grammar the tool tasks are written in, is not
// checked out next to it.
func acceptRoot(t *testing.T) string {
	t.Helper()
	root := repoRoot(t)
	if _, err := os.Stat(filepath.Join(root, toolFiles[0])); err != nil {
		t.Skipf("no coder checkout next to modelrunner: %v", err)
	}
	return root
}

func TestScoreModes(t *testing.T) {
	q := Q{Mode: "any", Gold: []string{"modelrunner/memory"}}
	if q.Score("it is in modelrunner/memory/store") != 0 || q.Score("in `modelrunner/memory`.") != 1 {
		t.Fatal("boundary")
	}
	n := Q{Mode: "num", Gold: []string{"1500"}}
	if n.Score("about 1,500 tokens") != 1 || n.Score("15000") != 0 {
		t.Fatal("num")
	}
	f := Q{Mode: "frac", Gold: []string{"a", "b"}}
	if f.Score("a only") != 0.5 {
		t.Fatal("frac")
	}
	if lo, hi := Wilson(8, 16); lo > 0.29 || hi < 0.71 {
		t.Fatal(lo, hi)
	}
}

func TestRepoLoad(t *testing.T) {
	root := acceptRoot(t)
	r, err := loadRepo(root, RepoDirs)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("docs %d go %d tests %d modules %v", len(r.Docs), len(r.Go), len(r.TestFile), r.Modules)
	ps := Paragraphs(r.Docs, 15, 200)
	fq := FactQuestions(ps, ps, 12, 1)
	t.Logf("paras %d fact questions %d", len(ps), len(fq))
	for _, q := range fq[:min(3, len(fq))] {
		t.Logf("%s -> %v", q.Text, q.Gold)
	}
	oq := OverviewQuestions(r, 6, 1)
	k := map[string]int{}
	for _, q := range oq {
		k[q.Kind]++
	}
	t.Logf("overview %v", k)
	for _, q := range oq {
		t.Logf("%s | %v", q.Text, q.Gold)
	}
}

func TestToolSchemaAndTasks(t *testing.T) {
	root := acceptRoot(t)
	cmds, err := ParseTool(filepath.Join(root, toolFiles[0]))
	if err != nil || len(cmds) < 10 {
		t.Fatal(err, len(cmds))
	}
	f, _ := ParseTool(filepath.Join(root, toolFiles[1]))
	cmds = append(cmds, f...)
	for _, c := range cmds[:6] {
		t.Log(c.Synopsis(), c.Tier)
	}
	call, ok, why := ParseCall(cmds, "Sure:\n```\ngo tool miner get file core/agent/run.go --from 3\n```")
	if !ok || call.Pos[0] != "core/agent/run.go" || call.Flags["--from"] != "3" {
		t.Fatal(call, ok, why)
	}
	if _, ok, _ := ParseCall(cmds, "go tool miner get file"); ok {
		t.Fatal("missing arg accepted")
	}
	if _, ok, _ := ParseCall(cmds, "go tool miner get file a.go --bogus 1"); ok {
		t.Fatal("unknown flag accepted")
	}
	r, _ := LoadRepo(root, RepoDirs, nil)
	ts := ToolTasks(r, 5, 1)
	k := map[string]int{}
	for _, x := range ts {
		k[x.Kind]++
	}
	t.Log(k)
	for _, x := range ts {
		t.Logf("%s | %s | %v", x.Kind, x.Text, x.Want)
	}
}
