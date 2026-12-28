package eval

import (
	"fmt"
	"math/rand"
	"path"
	"sort"
	"strings"
)

// Want is one accepted tool call: the command path ("go tool miner query file", "file open") and the accepted values of its first
// positional argument.
type Want struct {
	Cmd  string   `json:"cmd"`
	Arg0 []string `json:"arg0"`
}

// ToolTask is a natural-language task derived from the real repository with the expected tool call as truth.
type ToolTask struct {
	ID        string `json:"id"`
	Kind      string `json:"kind"`
	Text      string `json:"text"`
	Knowledge bool   `json:"knowledge"` // needs knowledge of the repository (the path / directory is NOT in the task text)
	Want      []Want `json:"want"`
}

func normArg(s string) string {
	s = strings.Trim(strings.TrimSpace(s), "\"'`")
	s = strings.TrimPrefix(s, "./")
	return strings.TrimSuffix(s, "/")
}

// Score judges a parsed call: valid (schema), tool (a wanted command), args (the first positional argument is accepted).
func (t ToolTask) Score(call ToolCall, valid bool) (v, tool, args bool) {
	if !valid || call.Cmd == nil {
		return false, false, false
	}
	full := call.Cmd.Bin + " " + call.Cmd.Path
	for _, w := range t.Want {
		if w.Cmd != full {
			continue
		}
		tool = true
		if len(call.Pos) == 0 {
			continue
		}
		for _, a := range w.Arg0 {
			if normArg(call.Pos[0]) == a {
				return true, true, true
			}
		}
	}
	return true, tool, false
}

// ToolTasks builds the tasks. Fabricated: the task wording (the `ask` templates of miner.tool where they exist). Truth: go/ast + file tree.
func ToolTasks(r *Repo, perKind int, seed int64) []ToolTask {
	const miner = "go tool miner"
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var out []ToolTask
	add := func(t ToolTask) { t.ID = fmt.Sprintf("%s-%d", t.Kind, len(out)); out = append(out, t) }
	files := append([]*GoFile(nil), r.Go...)
	rng.Shuffle(len(files), func(i, j int) { files[i], files[j] = files[j], files[i] })
	baseCount := map[string]int{}
	for _, f := range r.Go {
		baseCount[path.Base(f.Rel)]++
	}
	pick := func(n int, ok func(*GoFile) bool, f func(*GoFile)) {
		c := 0
		for _, g := range files {
			if c >= n {
				return
			}
			if ok(g) {
				f(g)
				c++
			}
		}
	}
	any := func(*GoFile) bool { return true }
	pick(perKind, any, func(g *GoFile) {
		add(ToolTask{Kind: "read-file", Text: "Show me " + g.Rel, Want: []Want{{miner + " query file", []string{g.Rel}}}})
	})
	pick(perKind, any, func(g *GoFile) {
		add(ToolTask{Kind: "imports", Text: "What does " + g.Rel + " import?", Want: []Want{{miner + " query imports", []string{g.Rel}}}})
	})
	pick(perKind, any, func(g *GoFile) {
		add(ToolTask{Kind: "outline", Text: "Give me a structural overview of " + g.Rel, Want: []Want{{miner + " query outline", []string{g.Rel}}}})
	})
	// symbols (unique names, >= 8 chars)
	var decls []*Decl
	for _, g := range files {
		for _, d := range g.Decls {
			if len(d.Name) >= 8 && len(r.ByName[d.Name]) == 1 && d.Recv == "" && ast_exported(d.Name) {
				decls = append(decls, d)
			}
		}
	}
	sort.SliceStable(decls, func(i, j int) bool { return false })
	rng.Shuffle(len(decls), func(i, j int) { decls[i], decls[j] = decls[j], decls[i] })
	next := func(kind string, n int, f func(d *Decl) ToolTask) {
		c := 0
		for len(decls) > 0 && c < n {
			d := decls[0]
			decls = decls[1:]
			if t := f(d); t.Text != "" {
				t.Kind = kind
				add(t)
				c++
			}
		}
	}
	next("fn-by-name", perKind, func(d *Decl) ToolTask {
		if d.Kind != "func" {
			return ToolTask{}
		}
		return ToolTask{Text: "Show me the source of the function " + d.Name, Want: []Want{{miner + " query function", []string{d.Name, d.File + ":" + d.Name}}}}
	})
	next("search-string", perKind, func(d *Decl) ToolTask {
		return ToolTask{Text: "Where does " + d.Name + " appear in the code base?", Want: []Want{{miner + " query search", []string{d.Name}}}}
	})
	next("open-defining-file", perKind, func(d *Decl) ToolTask {
		if d.Kind != "func" {
			return ToolTask{}
		}
		return ToolTask{Knowledge: true, Text: "Open the file that defines the function " + d.Name + " in the side panel.",
			Want: []Want{{"file open", []string{d.File, path.Base(d.File)}}}}
	})
	next("read-defining-file", perKind, func(d *Decl) ToolTask {
		if d.Kind != "type" {
			return ToolTask{}
		}
		return ToolTask{Knowledge: true, Text: "Show me the file that defines the type " + d.Name,
			Want: []Want{{miner + " query file", []string{d.File}}, {"file open", []string{d.File, path.Base(d.File)}}}}
	})
	next("list-package", perKind, func(d *Decl) ToolTask {
		return ToolTask{Knowledge: true, Text: "List the files in the directory of the package that defines " + d.Name + ".",
			Want: []Want{{miner + " list", []string{d.Dir}}}}
	})
	pick(perKind, func(g *GoFile) bool {
		_, has := r.TestFile[strings.TrimSuffix(g.Rel, ".go")+"_test.go"]
		return has && baseCount[path.Base(g.Rel)] == 1 && len(path.Base(g.Rel)) >= 9
	}, func(g *GoFile) {
		tf := strings.TrimSuffix(g.Rel, ".go") + "_test.go"
		add(ToolTask{Kind: "test-file", Knowledge: true, Text: "Show me the test file of " + path.Base(g.Rel),
			Want: []Want{{miner + " query file", []string{tf}}, {"file open", []string{tf, path.Base(tf)}}}})
	})
	return out
}
