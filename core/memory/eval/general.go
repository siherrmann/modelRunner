package eval

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math/rand"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// general.go: the generalisation suite. The overview questions of the main suite (size of a directory, what a package imports, where a name is defined, which
// document has a title) are asked again about a DIFFERENT corpus without any change of the system: by default every sibling project of the repository (the
// parent directory of --root) in languages other than Go -- Python, JavaScript / TypeScript, SQL, YAML, Markdown. Truth is computed from the file tree and from the
// text of the files by this harness (regular expressions for the declarations and imports of those languages live here and only here); the memory sees the same
// documents as for the main suite and knows nothing of any of the languages.

type generalSuite struct{}

func (generalSuite) Name() string { return "general" }
func (generalSuite) Doc() string {
	return "R2 generalisation: the overview questions on a polyglot non-Go corpus (the sibling projects: Python, JavaScript / TypeScript, Markdown), no change of the system"
}
func (generalSuite) NeedsModel() bool { return true }

// Thresholds: task W9 (5): on a second corpus the system reaches at least half of the planned targets of the main set (deps .5, size .8, doc-of-title .7, define .8).
func (generalSuite) Thresholds() []Threshold {
	const src = "W9 (5): >= 0.5 of the main set targets"
	return []Threshold{
		{Metric: "general.deps", Op: AtLeast, Bound: 0.25, MinN: 4, Source: src},
		{Metric: "general.size", Op: AtLeast, Bound: 0.4, MinN: 10, Source: src},
		{Metric: "general.doc-of-title", Op: AtLeast, Bound: 0.35, MinN: 10, Source: src},
		{Metric: "general.define", Op: AtLeast, Bound: 0.4, MinN: 10, Source: src},
	}
}

// treeExts are the file kinds of the second corpus.
var treeExts = map[string]bool{".py": true, ".md": true, ".js": true, ".ts": true, ".tsx": true, ".jsx": true, ".sql": true, ".yml": true, ".yaml": true, ".txt": true}

var treeSkip = map[string]bool{".git": true, "node_modules": true, ".venv": true, "venv": true, "__pycache__": true, ".dart_tool": true, "dist": true, "build": true,
	"site-packages": true, ".pytest_cache": true, ".idea": true, ".vscode": true, "vendor": true, "typings": true, ".next": true, "coverage": true}

type treeFile struct{ rel, text string }

// loadTree reads the text files of the projects below root (not the directories in skipTop, which are the repository itself), as repo-relative slash paths.
func loadTree(root string, skipTop map[string]bool) ([]treeFile, error) {
	var out []treeFile
	dir, err := os.OpenRoot(root)
	if errors.Is(err, fs.ErrNotExist) { // no tree, no files
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer func() { _ = dir.Close() }()
	err = filepath.Walk(root, func(p string, fi os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		rel, _ := filepath.Rel(root, p)
		rel = filepath.ToSlash(rel)
		if fi.IsDir() {
			if treeSkip[fi.Name()] || strings.HasPrefix(fi.Name(), "._") || rel != "." && !strings.Contains(rel, "/") && skipTop[fi.Name()] || strings.Count(rel, "/") > 7 {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasPrefix(fi.Name(), "._") || !treeExts[strings.ToLower(filepath.Ext(fi.Name()))] || fi.Size() < 200 || fi.Size() > 200<<10 {
			return nil
		}
		b, err := dir.ReadFile(rel)
		if err != nil || strings.ContainsRune(string(b[:min(len(b), 512)]), 0) {
			return nil
		}
		if isTestFile(rel) || !strings.Contains(rel, "/") { // files straight in the root belong to no project
			return nil
		}
		out = append(out, treeFile{rel, string(b)})
		return nil
	})
	sort.Slice(out, func(i, j int) bool { return out[i].rel < out[j].rel })
	return out, err
}

// isTestFile: the harness leaves test files out of the corpus the way the main suite leaves out the _test.go files.
func isTestFile(rel string) bool {
	b := strings.ToLower(path.Base(rel))
	return strings.HasSuffix(b, "_test.py") || strings.HasPrefix(b, "test_") || strings.Contains(b, ".test.") || strings.Contains(b, ".spec.") || strings.HasPrefix(b, "conftest")
}

var (
	rePyDef   = regexp.MustCompile(`(?m)^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+([A-Za-z_][A-Za-z0-9_]{7,})`)
	reJSDef   = regexp.MustCompile(`(?m)^[ \t]*(?:export[ \t]+)?(?:default[ \t]+)?(?:async[ \t]+)?(?:function|class)[ \t]+([A-Za-z_$][A-Za-z0-9_$]{7,})`)
	rePyRel   = regexp.MustCompile(`(?m)^[ \t]*from[ \t]+(\.+)([A-Za-z0-9_.]*)[ \t]+import`)
	reJSRel   = regexp.MustCompile(`(?:from[ \t]+|require\([ \t]*|import[ \t]*\([ \t]*|import[ \t]+)['"](\.{1,2}/[^'"]*)['"]`)
	reMdTitle = regexp.MustCompile(`(?m)^#{1,3}[ \t]+(.+?)[ \t]*$`)
)

// TreeQuestions builds the overview questions about a tree of text files. Fabricated: the wording (the same as the main set). Truth: the tree, the declarations
// and the relative imports of Python / JavaScript.
func TreeQuestions(files []treeFile, perKind int, seed int64) []Q {
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var qs []Q
	add := func(q Q) {
		q.ID = fmt.Sprintf("%s-%d", q.Kind, len(qs))
		qs = append(qs, q)
	}
	have := map[string]bool{}
	dirs := map[string][]treeFile{}
	for _, f := range files {
		have[f.rel] = true
		dirs[path.Dir(f.rel)] = append(dirs[path.Dir(f.rel)], f)
	}
	dirNames := func() []string {
		var l []string
		for d := range dirs {
			l = append(l, d)
		}
		sort.Strings(l)
		return l
	}()
	// define: a declaration in exactly one file
	defs := map[string][]string{}
	for _, f := range files {
		var re *regexp.Regexp
		switch strings.ToLower(path.Ext(f.rel)) {
		case ".py":
			re = rePyDef
		case ".js", ".ts", ".tsx", ".jsx":
			re = reJSDef
		default:
			continue
		}
		seen := map[string]bool{}
		for _, m := range re.FindAllStringSubmatch(f.text, -1) {
			if !seen[m[1]] {
				seen[m[1]] = true
				defs[m[1]] = append(defs[m[1]], f.rel)
			}
		}
	}
	var names []string
	for n, fs := range defs {
		if len(fs) == 1 {
			names = append(names, n)
		}
	}
	sort.Strings(names)
	rng.Shuffle(len(names), func(i, j int) { names[i], names[j] = names[j], names[i] })
	for i := 0; i < perKind && i < len(names); i++ {
		f := defs[names[i]][0]
		add(Q{Kind: "define", Text: fmt.Sprintf("In which directory of the project is the function %s defined? Give the directory path.", names[i]), Gold: []string{path.Dir(f)}, Mode: "dir", Need: []string{f}})
	}
	// deps: relative imports between directories
	imp := map[string]map[string]bool{}
	for _, f := range files {
		var targets []string
		switch strings.ToLower(path.Ext(f.rel)) {
		case ".py":
			for _, m := range rePyRel.FindAllStringSubmatch(f.text, -1) {
				if d, ok := pyRelDir(path.Dir(f.rel), len(m[1]), m[2], have); ok {
					targets = append(targets, d)
				}
			}
		case ".js", ".ts", ".tsx", ".jsx":
			for _, m := range reJSRel.FindAllStringSubmatch(f.text, -1) {
				if d, ok := jsRelDir(path.Dir(f.rel), m[1], have, dirs); ok {
					targets = append(targets, d)
				}
			}
		default:
			continue
		}
		for _, d := range targets {
			if d != path.Dir(f.rel) && len(dirs[d]) > 0 {
				if imp[path.Dir(f.rel)] == nil {
					imp[path.Dir(f.rel)] = map[string]bool{}
				}
				imp[path.Dir(f.rel)][d] = true
			}
		}
	}
	var dl []string
	for d, m := range imp {
		if len(m) >= 1 && len(m) <= 8 {
			dl = append(dl, d)
		}
	}
	sort.Strings(dl)
	rng.Shuffle(len(dl), func(i, j int) { dl[i], dl[j] = dl[j], dl[i] })
	for i := 0; i < perKind && i < len(dl); i++ {
		d := dl[i]
		var gold, need []string
		for t := range imp[d] {
			gold = append(gold, t)
		}
		sort.Strings(gold)
		for _, f := range dirs[d] {
			need = append(need, f.rel)
		}
		add(Q{Kind: "deps", Text: fmt.Sprintf("Name one other package (directory) of this project that the package in directory %s imports.", d), Gold: gold, Mode: "dir", Need: need})
	}
	// size: the files of the dominant kind in a directory
	var sl []string
	dom := map[string]string{}
	cnt := map[string]int{}
	for _, d := range dirNames {
		hist := map[string]int{}
		for _, f := range dirs[d] {
			hist[strings.ToLower(path.Ext(f.rel))]++
		}
		best, bn := "", 0
		for e, n := range hist {
			if n > bn || n == bn && e < best {
				best, bn = e, n
			}
		}
		if bn >= 3 && bn <= 40 {
			sl = append(sl, d)
			dom[d], cnt[d] = best, bn
		}
	}
	rng.Shuffle(len(sl), func(i, j int) { sl[i], sl[j] = sl[j], sl[i] })
	for i := 0; i < perKind && i < len(sl); i++ {
		d := sl[i]
		var need []string
		for _, f := range dirs[d] {
			need = append(need, f.rel)
		}
		add(Q{Kind: "size", Text: fmt.Sprintf("How many %s files does the directory %s contain (not counting subdirectories)? Answer with the number.", dom[d], d), Gold: []string{fmt.Sprint(cnt[d])}, Mode: "num", Need: need})
	}
	// doc-of-title: a Markdown document with a unique first heading of at least three words
	title := map[string]int{}
	type md struct{ rel, head string }
	var mds []md
	for _, f := range files {
		if strings.ToLower(path.Ext(f.rel)) != ".md" {
			continue
		}
		head := ""
		lines := strings.SplitN(f.text, "\n", 60)
		if m := reMdTitle.FindStringSubmatch(strings.Join(lines, "\n")); m != nil {
			head = strings.Trim(m[1], "*_` ")
		}
		if len(strings.Fields(head)) >= 3 {
			title[strings.ToLower(head)]++
			mds = append(mds, md{f.rel, head})
		}
	}
	rng.Shuffle(len(mds), func(i, j int) { mds[i], mds[j] = mds[j], mds[i] })
	n := 0
	for _, m := range mds {
		if n >= perKind || title[strings.ToLower(m.head)] != 1 {
			continue
		}
		add(Q{Kind: "doc-of-title", Text: fmt.Sprintf("Which stored document has the title %q? Answer with the file name.", m.head), Gold: []string{path.Base(m.rel)}, Mode: "any", Need: []string{m.rel}})
		n++
	}
	return qs
}

// pyRelDir resolves "from <dots><module> import" of a file in directory dir to the directory of the module (module files end the path).
func pyRelDir(dir string, dots int, module string, have map[string]bool) (string, bool) {
	cur := dir
	for i := 1; i < dots; i++ {
		if cur == "." || cur == "" {
			return "", false
		}
		cur = path.Dir(cur)
	}
	if module == "" {
		return cur, true
	}
	segs := strings.Split(module, ".")
	for _, s := range segs {
		next := path.Join(cur, s)
		if dirHas(have, next) {
			cur = next
			continue
		}
		return cur, true // a module file (or a symbol) of cur
	}
	return cur, true
}

// jsRelDir resolves "./x" and "../a/b" imports of a file in directory dir to the directory of the target (a directory, or the directory of the file).
func jsRelDir(dir, ref string, have map[string]bool, dirs map[string][]treeFile) (string, bool) {
	t := path.Join(dir, ref)
	if _, ok := dirs[t]; ok {
		return t, true
	}
	if _, ok := dirs[path.Dir(t)]; ok {
		return path.Dir(t), true
	}
	return "", false
}

func dirHas(have map[string]bool, d string) bool {
	for f := range have {
		if strings.HasPrefix(f, d+"/") {
			return true
		}
	}
	return false
}

type generalData struct {
	files []treeFile
	qs    []Q
	root  string
}

// corpus2Root is the tree of the second corpus: --corpus2, or the folder that holds the repository, whose sibling projects (the repository itself is
// left out by Setup) are the corpus.
func corpus2Root(env *Env) string {
	if env.Opts.Corpus2 != "" {
		return env.Opts.Corpus2
	}
	return filepath.Dir(env.path("."))
}

func (generalSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	root := corpus2Root(env)
	skipTop := map[string]bool{filepath.Base(env.path(".")): true, "gpuerWindows": true}
	files, err := loadTree(root, skipTop)
	if err != nil || len(files) == 0 {
		return Fixture{}, skip2("no second corpus below %s", root)
	}
	d := &generalData{files: files, root: root}
	d.qs = TreeQuestions(files, env.Opts.PerKind, env.Opts.Seed)
	if len(d.qs) < 8 {
		return Fixture{}, skip2("the second corpus %s yields only %d questions", root, len(d.qs))
	}
	kinds := map[string]int{}
	var parts []string
	for _, f := range files {
		parts = append(parts, f.rel, HashOf(f.text))
	}
	for _, q := range d.qs {
		kinds[q.Kind]++
	}
	b, _ := json.Marshal(d.qs)
	return Fixture{Hash: HashOf(append(parts, string(b))...), Items: len(d.qs), Data: d, Info: map[string]any{"files": len(files), "root": filepath.Base(root), "kinds": kinds}}, nil
}

func skip2(format string, a ...any) error { return skip(format, a...) }

func (generalSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	d := fx.Data.(*generalData)
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("general")
	res.Params = map[string]any{"seed": env.Opts.Seed, "perKind": env.Opts.PerKind, "files": len(d.files)}
	res.Note("%d files, %d questions %v", len(d.files), len(d.qs), fx.Info["kinds"])
	res.Print("%s\n", res.Notes[0])
	e, err := env.OpenBrain(pipe, env.FreshDir("general"))
	if err != nil {
		return res, err
	}
	defer e.Close()
	var docs []models.Document
	have := map[string]bool{}
	for _, f := range d.files {
		have[f.rel] = true
		docs = append(docs, models.Document{ID: f.rel, Version: 1, Text: f.text, Meta: map[string]string{"title": f.rel}})
	}
	st, err := e.IngestGlobal(ctx, docs)
	if err != nil {
		return res, err
	}
	res.Print("corpus: %d files, %d tokens in %v\n", st.Docs, st.Tokens, st.Elapsed.Round(time.Millisecond))
	applyBasePolicy(e, env.Turn)
	sc, err := overviewAsk(ctx, env, e, res, "base", "general", d.qs, have, nil)
	if err != nil {
		return res, err
	}
	res.Add(Metric{Name: "general.all", Value: sc.all.mean(), Unit: "score", N: int(sc.all.n)})
	for k, a := range sc.byKindAll {
		res.Add(Metric{Name: "general." + k, Value: a.mean(), Unit: "score", N: int(a.n)})
	}
	return res, nil
}
