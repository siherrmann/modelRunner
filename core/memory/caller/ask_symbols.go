package caller

import (
	"fmt"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// ask_symbols.go (W17 part 4): the symbol lines of the cards -- the declaration (signature) of a function, the exact list of its callers, the exported functions
// of a directory. Behind store.CardSymbols (default OFF) and only for views that carry a store.SymbolIndex (CardView.Symbols).

const (
	cardCallers = 8  // callers listed for a function
	cardSyms    = 14 // exported functions listed for a directory
)

type symbolSource interface{ Symbols() *store.SymbolIndex }

func symIndex(srcs []cardSource) *store.SymbolIndex {
	for _, s := range srcs {
		if ss, ok := s.(symbolSource); ok {
			if x := ss.Symbols(); x != nil {
				return x
			}
		}
	}
	return nil
}

// symbolLines: declaration + callers of a term; "" when the flag is off or the term is no function of the index.
func symbolLines(srcs []cardSource, term string, a ask) string {
	if !store.CardSymbols {
		return ""
	}
	x := symIndex(srcs)
	if x == nil {
		return ""
	}
	defs := x.Defs(term)
	if len(defs) == 0 {
		return ""
	}
	var sb strings.Builder
	d := defs[0]
	if len(defs) == 1 {
		fmt.Fprintf(&sb, "Declaration of %s: %s (file %s, directory %s).", term, d.Sig, d.File, dirOrRoot(d.Dir))
	} else {
		var fs []string
		for i, e := range defs {
			if i >= 4 {
				break
			}
			fs = append(fs, e.File)
		}
		fmt.Fprintf(&sb, "%s is declared %d times (files: %s).", term, len(defs), strings.Join(fs, ", "))
	}
	if cs := x.Callers(term); len(cs) > 0 {
		var ls []string
		for i, c := range cs {
			if i >= cardCallers {
				break
			}
			n := c.Name
			if c.Recv != "" {
				n = c.Recv + "." + c.Name
			}
			ls = append(ls, fmt.Sprintf("%s (in %s)", n, c.File))
		}
		more := ""
		if len(cs) > cardCallers {
			more = fmt.Sprintf(", and %d more", len(cs)-cardCallers)
		}
		fmt.Fprintf(&sb, " Functions that call %s (exact call graph, %d in total): %s%s.", term, len(cs), strings.Join(ls, ", "), more)
	} else if len(defs) == 1 && len(term) >= 6 {
		fmt.Fprintf(&sb, " No function of the stored sources calls %s (exact call graph).", term)
	}
	return sb.String()
}

// dirSymbolLine: the exported functions declared directly in a directory.
func dirSymbolLine(s cardSource, d string) string {
	if !store.CardSymbols {
		return ""
	}
	ss, ok := s.(symbolSource)
	if !ok || ss.Symbols() == nil {
		return ""
	}
	syms := ss.Symbols().Exported(d)
	if len(syms) == 0 {
		return ""
	}
	var ns []string
	for i, e := range syms {
		if i >= cardSyms {
			break
		}
		n := e.Name
		if e.Recv != "" {
			n = e.Recv + "." + e.Name
		}
		ns = append(ns, n)
	}
	more := ""
	if len(syms) > cardSyms {
		more = fmt.Sprintf(", and %d more", len(syms)-cardSyms)
	}
	return fmt.Sprintf("\nExported functions declared directly in %s (%d): %s%s.", d, len(syms), strings.Join(ns, ", "), more)
}
