package memory

import (
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The module boundary between the miner and the model runner: the miner may import modelrunner (it plugs the models into its library), modelrunner never imports the miner.
// The memory's text store therefore defines its own feeding contract in plain values (models.SourceAtom / models.AtomSource, brain.SyncAtoms) and the miner's command layer
// (miner/cmd/kb `kb memory sync`) adapts its catalog to it. Checked on every Go file of the module, tests and every build tag included (imports only).
//
// Run: cd modelrunner && go test -timeout 120s -count=1 -run DepguardNoMiner ./memory/
func TestDepguardNoMiner(t *testing.T) {
	root := moduleRoot(t)
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if n := d.Name(); n == ".cache" || n == "node_modules" || n == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(p, ".go") {
			return nil
		}
		f, perr := parser.ParseFile(token.NewFileSet(), p, nil, parser.ImportsOnly)
		if perr != nil {
			return nil // a file that does not parse is another test's problem
		}
		rel, _ := filepath.Rel(root, p)
		for _, im := range f.Imports {
			path, _ := strconv.Unquote(im.Path.Value)
			if path == "miner" || strings.HasPrefix(path, "miner/") || path == "github.com/siherrmann/miner" || strings.HasPrefix(path, "github.com/siherrmann/miner/") {
				t.Errorf("%s imports %s: modelrunner must not know the miner (the miner depends on modelrunner, never the other way round)", filepath.ToSlash(rel), path)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// The feeding contract of the text store is plain values: models/source.go may import the standard library only (no miner type, no gpuer type can leak into it).
func TestDepguardSourceContractIsPlain(t *testing.T) {
	f, err := parser.ParseFile(token.NewFileSet(), filepath.Join(moduleRoot(t), "core/memory", "models", "source.go"), nil, parser.ImportsOnly)
	if err != nil {
		t.Fatal(err)
	}
	for _, im := range f.Imports {
		path, _ := strconv.Unquote(im.Path.Value)
		if strings.Contains(strings.SplitN(path, "/", 2)[0], ".") {
			t.Errorf("models/source.go imports %s: the feeding contract uses the standard library only", path)
		}
	}
}
