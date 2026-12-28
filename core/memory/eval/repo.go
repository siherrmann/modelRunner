package eval

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// Decl is a top-level Go declaration of the repository (ground truth from go/ast).
type Decl struct {
	Name, Kind, Recv string // Kind func|type|var|const
	File             string // repo-relative, forward slashes
	Dir              string // repo-relative directory = "package"
	Line             int
	Calls            []string
}

// GoFile is one parsed non-test Go file.
type GoFile struct {
	Rel, Dir, Pkg string
	Imports       []string // internal imports resolved to repo-relative directories
	Decls         []*Decl
	Tests         []string // names of Test/Benchmark functions when this is a _test file (then Decls is empty)
	Bytes         int
}

// Doc is one markdown/text document.
type Doc struct {
	Rel      string
	Text     string
	Sections []Section
}

// Section is a markdown section (heading + body up to the next heading).
type Section struct {
	Head, Body string
	Level      int
}

// Repo is the real repository material: documents, Go files, test files, import graph.
type Repo struct {
	Root     string
	Docs     []*Doc
	Go       []*GoFile // non-test files
	TestFile map[string]*GoFile
	ByName   map[string][]*Decl // top-level name -> declarations
	Modules  map[string]string  // module path -> repo-relative directory
}

var skipDir = map[string]bool{".git": true, ".cache": true, "node_modules": true, "_quarantine": true, "vendor": true, "testdata": true, "archive": true,
	"bin": true, "mocks": true, "assets": true, "dist": true, "view": true}

// LoadRepo reads the repository under root; goDirs lists the repo-relative directories whose non-test Go files are loaded
// (empty = none), docGlobs the markdown/text globs (relative to root). Files with generated headers and *.pb.go are skipped.
func LoadRepo(root string, goDirs []string, docGlobs []string) (*Repo, error) {
	r := &Repo{Root: root, TestFile: map[string]*GoFile{}, ByName: map[string][]*Decl{}, Modules: map[string]string{}}
	// modules (go.mod "module" lines anywhere shallow)
	dir, err := os.OpenRoot(root)
	if err != nil {
		return nil, err
	}
	defer func() { _ = dir.Close() }()
	_ = filepath.Walk(root, func(p string, fi os.FileInfo, err error) error {
		if err != nil {
			return nil
		}
		if fi.IsDir() {
			if skipDir[fi.Name()] || strings.Count(strings.TrimPrefix(filepath.ToSlash(p), filepath.ToSlash(root)), "/") > 2 {
				return filepath.SkipDir
			}
			return nil
		}
		if fi.Name() == "go.mod" {
			rel, _ := filepath.Rel(root, p)
			b, _ := dir.ReadFile(rel)
			if m := modulePath(b); m != "" {
				r.Modules[m] = filepath.ToSlash(filepath.Dir(rel))
			}
		}
		return nil
	})
	for _, g := range docGlobs {
		m, _ := filepath.Glob(filepath.Join(root, g))
		sort.Strings(m)
		for _, f := range m {
			b, err := os.ReadFile(f) // #nosec G304 -- the evaluation reads the repository and files the user names
			if err != nil || len(b) < 400 {
				continue
			}
			rel, _ := filepath.Rel(root, f)
			d := &Doc{Rel: filepath.ToSlash(rel), Text: string(b)}
			d.Sections = splitSections(d.Text)
			r.Docs = append(r.Docs, d)
		}
	}
	fset := token.NewFileSet()
	for _, gd := range goDirs {
		base := filepath.Join(root, gd)
		_ = filepath.Walk(base, func(p string, fi os.FileInfo, err error) error {
			if err != nil {
				return nil
			}
			if fi.IsDir() {
				if skipDir[fi.Name()] && p != base {
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, ".pb.go") {
				return nil
			}
			f, err := parser.ParseFile(fset, p, nil, parser.ParseComments)
			if err != nil {
				return nil
			}
			rel, _ := filepath.Rel(root, p)
			rel = filepath.ToSlash(rel)
			gf := &GoFile{Rel: rel, Dir: filepath.ToSlash(filepath.Dir(rel)), Pkg: f.Name.Name, Bytes: int(fi.Size())}
			if strings.HasSuffix(p, "_test.go") {
				for _, dcl := range f.Decls {
					if fd, ok := dcl.(*ast.FuncDecl); ok && fd.Recv == nil && (strings.HasPrefix(fd.Name.Name, "Test") || strings.HasPrefix(fd.Name.Name, "Benchmark")) {
						gf.Tests = append(gf.Tests, fd.Name.Name)
					}
				}
				r.TestFile[rel] = gf
				return nil
			}
			for _, im := range f.Imports {
				ip := strings.Trim(im.Path.Value, "\"")
				if dir, ok := r.resolve(ip); ok {
					gf.Imports = append(gf.Imports, dir)
				}
			}
			for _, dcl := range f.Decls {
				line := fset.Position(dcl.Pos()).Line
				switch x := dcl.(type) {
				case *ast.FuncDecl:
					d := &Decl{Name: x.Name.Name, Kind: "func", File: rel, Dir: gf.Dir, Line: line}
					if x.Recv != nil && len(x.Recv.List) > 0 {
						d.Recv = exprName(x.Recv.List[0].Type)
					}
					if x.Body != nil {
						ast.Inspect(x.Body, func(n ast.Node) bool {
							if ce, ok := n.(*ast.CallExpr); ok {
								switch fx := ce.Fun.(type) {
								case *ast.Ident:
									d.Calls = append(d.Calls, fx.Name)
								case *ast.SelectorExpr:
									d.Calls = append(d.Calls, fx.Sel.Name)
								}
							}
							return true
						})
					}
					gf.Decls = append(gf.Decls, d)
				case *ast.GenDecl:
					if x.Tok == token.IMPORT {
						continue
					}
					for _, sp := range x.Specs {
						if ts, ok := sp.(*ast.TypeSpec); ok {
							gf.Decls = append(gf.Decls, &Decl{Name: ts.Name.Name, Kind: "type", File: rel, Dir: gf.Dir, Line: line})
						}
					}
				}
			}
			r.Go = append(r.Go, gf)
			return nil
		})
	}
	sort.Slice(r.Go, func(i, j int) bool { return r.Go[i].Rel < r.Go[j].Rel })
	for _, gf := range r.Go {
		for _, d := range gf.Decls {
			r.ByName[d.Name] = append(r.ByName[d.Name], d)
		}
	}
	if len(r.Go) == 0 && len(r.Docs) == 0 {
		return nil, fmt.Errorf("accept: no material under %s", root)
	}
	return r, nil
}

// modulePath is the module path a go.mod declares ("" when it declares none).
func modulePath(goMod []byte) string {
	for _, ln := range strings.Split(string(goMod), "\n") {
		if strings.HasPrefix(ln, "module ") {
			return strings.Trim(strings.TrimSpace(strings.TrimPrefix(ln, "module ")), `"`)
		}
	}
	return ""
}

// resolve maps an import path of one of the repository's modules to a repo-relative directory.
func (r *Repo) resolve(ip string) (string, bool) {
	best, bl := "", -1
	for m, dir := range r.Modules {
		if (ip == m || strings.HasPrefix(ip, m+"/")) && len(m) > bl {
			best, bl = path2(dir, strings.TrimPrefix(strings.TrimPrefix(ip, m), "/")), len(m)
		}
	}
	return best, bl >= 0
}

func path2(a, b string) string {
	if a == "." || a == "" {
		return b
	}
	if b == "" {
		return a
	}
	return a + "/" + b
}

func exprName(e ast.Expr) string {
	switch x := e.(type) {
	case *ast.StarExpr:
		return exprName(x.X)
	case *ast.Ident:
		return x.Name
	case *ast.IndexExpr:
		return exprName(x.X)
	}
	return ""
}

var headRE = regexp.MustCompile(`^(#{1,6})\s+(.*\S)\s*$`)

func splitSections(t string) []Section {
	var out []Section
	var cur *Section
	inFence := false
	for _, ln := range strings.Split(t, "\n") {
		ln = strings.TrimRight(ln, "\r")
		if strings.HasPrefix(strings.TrimSpace(ln), "```") {
			inFence = !inFence
		}
		if m := headRE.FindStringSubmatch(ln); m != nil && !inFence {
			if cur != nil {
				out = append(out, *cur)
			}
			cur = &Section{Head: m[2], Level: len(m[1])}
			continue
		}
		if cur != nil {
			cur.Body += ln + "\n"
		}
	}
	if cur != nil {
		out = append(out, *cur)
	}
	return out
}

// Dirs returns the repo-relative directories that contain loaded non-test Go files, with their file lists.
func (r *Repo) Dirs() map[string][]*GoFile {
	m := map[string][]*GoFile{}
	for _, f := range r.Go {
		m[f.Dir] = append(m[f.Dir], f)
	}
	return m
}

// DirImports is the internal import graph: directory -> sorted distinct imported directories (excluding itself).
func (r *Repo) DirImports() map[string][]string {
	seen := map[string]map[string]bool{}
	for _, f := range r.Go {
		for _, im := range f.Imports {
			if im == f.Dir {
				continue
			}
			if seen[f.Dir] == nil {
				seen[f.Dir] = map[string]bool{}
			}
			seen[f.Dir][im] = true
		}
	}
	out := map[string][]string{}
	for d, s := range seen {
		for x := range s {
			out[d] = append(out[d], x)
		}
		sort.Strings(out[d])
	}
	return out
}

// Callers: unambiguous callee (defined once as a func, name >= 6 chars) -> declarations that call it.
func (r *Repo) Callers() map[*Decl][]*Decl {
	out := map[*Decl][]*Decl{}
	for _, f := range r.Go {
		for _, d := range f.Decls {
			if d.Kind != "func" {
				continue
			}
			seen := map[string]bool{}
			for _, c := range d.Calls {
				if seen[c] || len(c) < 6 {
					continue
				}
				seen[c] = true
				var fs []*Decl
				for _, x := range r.ByName[c] {
					if x.Kind == "func" {
						fs = append(fs, x)
					}
				}
				if len(fs) == 1 && fs[0] != d {
					out[fs[0]] = append(out[fs[0]], d)
				}
			}
		}
	}
	return out
}
