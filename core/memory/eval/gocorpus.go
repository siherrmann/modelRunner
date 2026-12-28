// gocorpus.go: derives ground truth for the emergent memory from the real
// repository (go/ast for code, heading lines for documents). It is used ONLY
// by evaluations: nothing here is an input of the memory itself.

package eval

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// GoDecl is a top-level declaration with its token range in the corpus.
type GoDecl struct {
	Name         string
	Recv         string
	File         string
	Start, End   int // token range
	Byte0, Byte1 int
	Calls        []string // called identifier names
	Kind         string
}

// GoCorpus is the concatenated stream plus truth.
type GoCorpus struct {
	Text    string
	Spans   []models.Span
	Files   []FileInfo
	Decls   []*GoDecl
	ByName  map[string][]*GoDecl
	Imports map[string][]ImportRef // import path last element -> refs
}

// FileInfo locates one file in the stream.
type FileInfo struct {
	Path         string
	Byte0, Byte1 int
	Tok0, Tok1   int
}

// ImportRef is one import spec.
type ImportRef struct {
	File       string
	Tok0, Tok1 int
}

func (c *GoCorpus) tokAt(b int) int {
	return sort.Search(len(c.Spans), func(i int) bool { return c.Spans[i].Start >= b })
}

// LoadGoRepo parses all non-test .go files under root (sorted), skipping
// directories named in skip.
func LoadGoRepo(root string, skip map[string]bool, maxFiles int) (*GoCorpus, error) {
	var paths []string
	err := filepath.Walk(root, func(p string, fi os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		if fi.IsDir() {
			if skip[fi.Name()] || strings.HasPrefix(fi.Name(), ".") {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") {
			paths = append(paths, p)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(paths)
	if maxFiles > 0 && len(paths) > maxFiles {
		paths = paths[:maxFiles]
	}
	c := &GoCorpus{ByName: map[string][]*GoDecl{}, Imports: map[string][]ImportRef{}}
	var sb strings.Builder
	type pf struct {
		f    *ast.File
		fs   *token.FileSet
		base int
		path string
		size int
	}
	var files []pf
	for _, p := range paths {
		src, err := os.ReadFile(p) // #nosec G304 -- the evaluation reads the repository and files the user names
		if err != nil {
			continue
		}
		fs := token.NewFileSet()
		f, err := parser.ParseFile(fs, p, src, parser.ParseComments)
		if err != nil {
			continue
		}
		base := sb.Len()
		sb.Write(src)
		sb.WriteString("\n\n")
		files = append(files, pf{f, fs, base, p, len(src)})
		c.Files = append(c.Files, FileInfo{Path: p, Byte0: base, Byte1: base + len(src)})
	}
	c.Text = sb.String()
	c.Spans = store.TokenizeSpans(c.Text)
	for i, p := range files {
		c.Files[i].Tok0 = c.tokAt(c.Files[i].Byte0)
		c.Files[i].Tok1 = c.tokAt(c.Files[i].Byte1)
		off := func(pos token.Pos) int { return p.base + p.fs.Position(pos).Offset }
		for _, im := range p.f.Imports {
			path := strings.Trim(im.Path.Value, `"`)
			last := path[strings.LastIndex(path, "/")+1:]
			c.Imports[last] = append(c.Imports[last], ImportRef{File: p.path, Tok0: c.tokAt(off(im.Pos())), Tok1: c.tokAt(off(im.End()))})
		}
		for _, dcl := range p.f.Decls {
			d := &GoDecl{File: p.path}
			start := dcl.Pos()
			switch x := dcl.(type) {
			case *ast.FuncDecl:
				d.Name, d.Kind = x.Name.Name, "func"
				if x.Recv != nil && len(x.Recv.List) > 0 {
					d.Recv = exprName(x.Recv.List[0].Type)
				}
				if x.Doc != nil {
					start = x.Doc.Pos()
				}
				if x.Body != nil {
					ast.Inspect(x.Body, func(n ast.Node) bool {
						if ce, ok := n.(*ast.CallExpr); ok {
							switch f := ce.Fun.(type) {
							case *ast.Ident:
								d.Calls = append(d.Calls, f.Name)
							case *ast.SelectorExpr:
								d.Calls = append(d.Calls, f.Sel.Name)
							}
						}
						return true
					})
				}
			case *ast.GenDecl:
				if x.Tok == token.IMPORT {
					continue
				}
				d.Kind = x.Tok.String()
				if x.Doc != nil {
					start = x.Doc.Pos()
				}
				if len(x.Specs) > 0 {
					if ts, ok := x.Specs[0].(*ast.TypeSpec); ok {
						d.Name = ts.Name.Name
					}
				}
			}
			d.Byte0, d.Byte1 = off(start), off(dcl.End())
			d.Start, d.End = c.tokAt(d.Byte0), c.tokAt(d.Byte1)
			c.Decls = append(c.Decls, d)
			if d.Name != "" {
				c.ByName[d.Name] = append(c.ByName[d.Name], d)
			}
		}
	}
	return c, nil
}

// CallEdges returns unambiguous caller->callee edges: callee names defined
// exactly once in the repo (as func or method).
func (c *GoCorpus) CallEdges() map[[2]*GoDecl]bool {
	out := map[[2]*GoDecl]bool{}
	for _, d := range c.Decls {
		if d.Kind != "func" {
			continue
		}
		for _, name := range d.Calls {
			ds := c.ByName[name]
			var fs []*GoDecl
			for _, x := range ds {
				if x.Kind == "func" {
					fs = append(fs, x)
				}
			}
			if len(fs) == 1 && fs[0] != d && len(name) >= 5 {
				out[[2]*GoDecl{d, fs[0]}] = true
			}
		}
	}
	return out
}
