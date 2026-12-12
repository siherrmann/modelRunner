package knowledge

import (
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The contract of the model side of the three-part split (plans/three-layer-split.md): the packages under knowledge/ speak plain data and never import the miner (nor, since
// the module graph forbids it, anything that does). Two checks over every Go file of the tree, tests included:
//
//  1. no file imports "miner" or "miner/..." (also github.com/siherrmann/miner...);
//  2. every types.go -- the file that holds the request / result types of a package -- imports the standard library only, so no gpuer, modelrunner or miner type can leak into
//     the data an application passes across the boundary.
//
// memory/depguard_miner_test.go checks the first rule for the whole module; this test keeps it next to the packages and adds the second.
//
// Run: cd modelrunner && go test -timeout 60s -count=1 ./knowledge/
func TestKnowledgeTreeIsPlainAndFreeOfTheMiner(t *testing.T) {
	err := filepath.WalkDir(".", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(p, ".go") {
			return err
		}
		f, perr := parser.ParseFile(token.NewFileSet(), p, nil, parser.ImportsOnly)
		if perr != nil {
			t.Errorf("%s: %v", p, perr)
			return nil
		}
		for _, im := range f.Imports {
			path, _ := strconv.Unquote(im.Path.Value)
			if path == "miner" || strings.HasPrefix(path, "miner/") || strings.HasPrefix(path, "github.com/siherrmann/miner") {
				t.Errorf("%s imports %s: the model side must not know the miner", filepath.ToSlash(p), path)
			}
			if filepath.Base(p) == "types.go" && strings.Contains(strings.SplitN(path, "/", 2)[0], ".") {
				t.Errorf("%s imports %s: types.go holds plain data and may import the standard library only", filepath.ToSlash(p), path)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// Every function package of the tree has a types.go (the plain contract), and the package list is the one the plan names.
func TestKnowledgeSubpackagesHavePlainTypes(t *testing.T) {
	for _, pkg := range []string{"embedder", "entities", "selector", "headsync"} {
		if _, err := parser.ParseFile(token.NewFileSet(), filepath.Join(pkg, "types.go"), nil, parser.ImportsOnly); err != nil {
			t.Errorf("%s/types.go: %v", pkg, err)
		}
	}
}
