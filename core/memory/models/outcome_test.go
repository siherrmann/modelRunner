package models

import "testing"

func TestNormalizeCall(t *testing.T) {
	for in, want := range map[string]string{
		"  grep   -rn  \"two  words\"   pkg/  ": `grep -rn "two  words" pkg/`,
		"```\ngo test ./...\n```":               "go test ./...",
		"```bash\n$ ls -la   src\n```":          "ls -la src",
		"`cat main.go`":                         "cat main.go",
		"read_file\tpath='a b/c.txt'\n":         "read_file path='a b/c.txt'",
		"":                                      "",
		"find . -name   '*.go'  |  wc -l":       "find . -name '*.go' | wc -l",
	} {
		if got := NormalizeCall(in); got != want {
			t.Errorf("NormalizeCall(%q) = %q, want %q", in, got, want)
		}
		if again := NormalizeCall(want); again != want {
			t.Errorf("not idempotent on %q: %q", want, again)
		}
	}
}

func TestClassifyResult(t *testing.T) {
	for _, c := range []struct {
		exit int
		out  string
		want OutcomeClass
	}{
		{0, "main.go\nutil.go\n", ClassOK},
		{0, "  \n", ClassEmpty},
		{1, "cat: nope.txt: No such file or directory", ClassMissingPath},
		{1, "--- FAIL: TestX (0.00s)\nFAIL\tpkg\t0.1s", ClassTestRed},
		{2, "unknown flag --type", ClassError},
	} {
		if got := ClassifyResult(c.exit, c.out); got != c.want {
			t.Errorf("ClassifyResult(%d, %q) = %s, want %s", c.exit, c.out, got, c.want)
		}
	}
	if !ClassOK.Success() || ClassEmpty.Success() || ClassEmpty.Hard() || !ClassMissingPath.Hard() || !OutcomeClass("test-red").Valid() || OutcomeClass("x").Valid() {
		t.Fatal("class predicates")
	}
}

func TestOutcomeCoRetrievalAndTouches(t *testing.T) {
	o := Outcome{Kind: OutcomeRecall, Seq: 5, Refs: []uint64{1, 2, 3}, Ground: []uint64{2}}
	co, ok := o.CoRetrieval()
	if !ok || !co.Grounded() || len(co.Blocks) != 3 || co.Seq != 5 {
		t.Fatalf("%+v", co)
	}
	o.Ground = nil
	if co, _ := o.CoRetrieval(); co.Grounded() {
		t.Fatal("an answer that used no block is not grounded")
	}
	if _, ok := (Outcome{Kind: OutcomeRecall, Refs: []uint64{1}}).CoRetrieval(); ok {
		t.Fatal("one block is no co-retrieval")
	}
	if _, ok := (Outcome{Kind: OutcomeTool, Refs: []uint64{1, 2}}).CoRetrieval(); ok {
		t.Fatal("only recall records co-retrieve")
	}
	if !o.Touches(map[Ref]bool{3: true}) || o.Touches(map[Ref]bool{9: true}) {
		t.Fatal("Touches")
	}
}
