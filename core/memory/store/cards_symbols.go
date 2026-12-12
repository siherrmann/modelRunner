package store

import (
	"bytes"
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"sort"
	"strings"
)

// cards_symbols.go (W17 part 4): OPTIONAL language-aware side table of the card index -- exported functions with their signatures and an exact call graph
// of Go sources (go/ast), so that the overview cards can answer "which functions call F" and "what does package P export" (the generic cards can not: the call
// relation is not in a word/path scan). Everything here is behind CardSymbols (default OFF): nothing in ingest or in the renderers changes unless a caller
// sets the flag AND attaches a SymbolIndex to the CardIndex (SetSymbols). The production ingest path does not feed it yet.

// CardSymbols switches the symbol lines of the card renderers (caller.CardsFor). Default false.
var CardSymbols = false

// Symbol is one top-level function or method of a Go source.
type Symbol struct {
	Name string
	Recv string // receiver type name, "" for a plain function
	Sig  string // one-line signature "func (r *T) Name(a int) error"
	Doc  string // first sentence of the doc comment
	Line int
}

// Exported reports whether the symbol is an exported plain function or an exported method of an exported type.
func (s Symbol) Exported() bool {
	return s.Name != "" && s.Name[0] >= 'A' && s.Name[0] <= 'Z' && (s.Recv == "" || s.Recv[0] >= 'A' && s.Recv[0] <= 'Z')
}

// FileSymbols is what ExtractSymbols reads from one Go source.
type FileSymbols struct {
	Name    string // source id (path)
	Pkg     string
	PkgDoc  string              // first sentence of the package doc comment of this file ("" = none)
	Imports []string            // import paths as written
	Syms    []Symbol            // top-level functions and methods, source order
	Calls   map[string][]string // symbol key ("Name" or "Recv.Name") -> distinct called names (identifier or selector name), sorted
}

// SymKey is the key of a symbol in FileSymbols.Calls.
func SymKey(s Symbol) string {
	if s.Recv != "" {
		return s.Recv + "." + s.Name
	}
	return s.Name
}

// ExtractSymbols parses a Go source (go/parser, comments included). nil when the text does not parse or the name is not a .go file.
func ExtractSymbols(name, src string) *FileSymbols {
	if !strings.HasSuffix(name, ".go") {
		return nil
	}
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, name, src, parser.ParseComments)
	if err != nil {
		return nil
	}
	fs := &FileSymbols{Name: name, Pkg: f.Name.Name, Calls: map[string][]string{}}
	if f.Doc != nil {
		fs.PkgDoc = firstSentence(f.Doc.Text())
	}
	for _, im := range f.Imports {
		fs.Imports = append(fs.Imports, strings.Trim(im.Path.Value, "\"`"))
	}
	for _, d := range f.Decls {
		fd, ok := d.(*ast.FuncDecl)
		if !ok {
			continue
		}
		s := Symbol{Name: fd.Name.Name, Line: fset.Position(fd.Pos()).Line}
		if fd.Recv != nil && len(fd.Recv.List) > 0 {
			s.Recv = recvName(fd.Recv.List[0].Type)
		}
		var sb bytes.Buffer
		_ = printer.Fprint(&sb, fset, &ast.FuncDecl{Recv: fd.Recv, Name: fd.Name, Type: fd.Type})
		s.Sig = strings.Join(strings.Fields(sb.String()), " ")
		if len(s.Sig) > 140 {
			s.Sig = s.Sig[:140] + "..."
		}
		if fd.Doc != nil {
			s.Doc = firstSentence(fd.Doc.Text())
		}
		fs.Syms = append(fs.Syms, s)
		if fd.Body != nil {
			seen := map[string]bool{}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				if ce, ok := n.(*ast.CallExpr); ok {
					switch fx := ce.Fun.(type) {
					case *ast.Ident:
						seen[fx.Name] = true
					case *ast.SelectorExpr:
						seen[fx.Sel.Name] = true
					}
				}
				return true
			})
			var cs []string
			for c := range seen {
				cs = append(cs, c)
			}
			sort.Strings(cs)
			fs.Calls[SymKey(s)] = cs
		}
	}
	return fs
}

func recvName(e ast.Expr) string {
	switch x := e.(type) {
	case *ast.StarExpr:
		return recvName(x.X)
	case *ast.Ident:
		return x.Name
	case *ast.IndexExpr:
		return recvName(x.X)
	case *ast.IndexListExpr:
		return recvName(x.X)
	}
	return ""
}

func firstSentence(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	if i := strings.Index(s, ". "); i > 0 {
		s = s[:i+1]
	}
	if len(s) > 160 {
		s = s[:160]
	}
	return s
}

// SymRef is a symbol with the source it lives in.
type SymRef struct {
	Symbol
	File string
	Dir  string
}

// SymbolIndex aggregates the FileSymbols of many sources. Add replaces the entry of a source with the same name (a changed document), so it is incremental.
type SymbolIndex struct {
	files   map[string]*FileSymbols
	dirty   bool
	defs    map[string][]SymRef // name -> function declarations (plain functions and methods)
	callers map[string][]SymRef // unique callee name -> callers
}

// NewSymbolIndex returns an empty index.
func NewSymbolIndex() *SymbolIndex { return &SymbolIndex{files: map[string]*FileSymbols{}} }

// Add inserts (or replaces) one source. Test files are ignored (their functions are not part of the API).
func (x *SymbolIndex) Add(fs *FileSymbols) {
	if fs == nil || strings.HasSuffix(fs.Name, "_test.go") {
		return
	}
	x.files[fs.Name] = fs
	x.dirty = true
}

// Remove drops a source.
func (x *SymbolIndex) Remove(name string) {
	if _, ok := x.files[name]; ok {
		delete(x.files, name)
		x.dirty = true
	}
}

func dirOfName(n string) string {
	if i := strings.LastIndexByte(n, '/'); i >= 0 {
		return n[:i]
	}
	return ""
}

func (x *SymbolIndex) build() {
	if !x.dirty && x.defs != nil {
		return
	}
	x.defs = map[string][]SymRef{}
	x.callers = map[string][]SymRef{}
	names := make([]string, 0, len(x.files))
	for n := range x.files {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		for _, s := range x.files[n].Syms {
			x.defs[s.Name] = append(x.defs[s.Name], SymRef{s, n, dirOfName(n)})
		}
	}
	for _, n := range names {
		fs := x.files[n]
		for _, s := range fs.Syms {
			for _, c := range fs.Calls[SymKey(s)] {
				d := x.defs[c]
				// exact rule (the same the evaluation uses): the callee is a name of >= 6 bytes declared exactly once as a function/method, and not the caller itself
				if len(c) < 6 || len(d) != 1 || d[0].File == n && d[0].Name == s.Name && d[0].Recv == s.Recv {
					continue
				}
				x.callers[c] = append(x.callers[c], SymRef{s, n, dirOfName(n)})
			}
		}
	}
	x.dirty = false
}

// Callers of a function name: the functions whose body calls it (empty unless the name is declared exactly once and has >= 6 bytes).
func (x *SymbolIndex) Callers(name string) []SymRef {
	x.build()
	return x.callers[name]
}

// Defs returns the declarations of a name.
func (x *SymbolIndex) Defs(name string) []SymRef {
	x.build()
	return x.defs[name]
}

// Exported lists the exported functions and methods declared in the Go files directly in dir, source-file order.
func (x *SymbolIndex) Exported(dir string) []SymRef {
	var names []string
	for n := range x.files {
		if dirOfName(n) == dir {
			names = append(names, n)
		}
	}
	sort.Strings(names)
	var out []SymRef
	for _, n := range names {
		for _, s := range x.files[n].Syms {
			if s.Exported() {
				out = append(out, SymRef{s, n, dir})
			}
		}
	}
	return out
}

// Files returns the FileSymbols (read only).
func (x *SymbolIndex) Files() map[string]*FileSymbols { return x.files }

// SetSymbols attaches a symbol index to the card index (nil detaches).
func (x *CardIndex) SetSymbols(s *SymbolIndex) { x.sym = s }

// Symbols returns the attached symbol index or nil.
func (x *CardIndex) Symbols() *SymbolIndex { return x.sym }

// Symbols returns the symbol index of the viewed card index (nil when none is attached).
func (c *CardView) Symbols() *SymbolIndex {
	if c == nil || c.ix == nil {
		return nil
	}
	return c.ix.sym
}
