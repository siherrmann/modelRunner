package eval

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

// ToolArg is one argument of a tool command (coder's .tool grammar: `arg <name> <type> [req pos rep =--flag short=-f ...]`).
type ToolArg struct {
	Name, Type string
	Req, Pos   bool
	Flag       string // "--limit"
	Short      string
}

// ToolCmd is one command of a tool definition.
type ToolCmd struct {
	Bin, Path, Doc string
	Args           []ToolArg
	Uses           []string
	Asks           []string
	Tier           string
}

// Schema is a parsed .tool file set (the REAL tool definitions of the coder).
type Schema struct{ Cmds []*ToolCmd }

// ParseTool parses one coder `.tool` definition file.
func ParseTool(path string) ([]*ToolCmd, error) {
	b, err := os.ReadFile(path) // #nosec G304 -- the evaluation reads the repository and files the user names
	if err != nil {
		return nil, err
	}
	var cmds []*ToolCmd
	var cur *ToolCmd
	bin := ""
	for _, ln := range strings.Split(strings.ReplaceAll(string(b), "\r", ""), "\n") {
		if len(ln) < 4 || strings.HasPrefix(ln, "#") {
			continue
		}
		tag, rest := ln[:3], strings.TrimSpace(ln[3:])
		switch tag {
		case "bin":
			bin = rest
		case "cmd":
			p, doc, _ := strings.Cut(rest, " : ")
			cur = &ToolCmd{Bin: bin, Path: strings.TrimSpace(p), Doc: strings.TrimSpace(doc)}
			cmds = append(cmds, cur)
		case "rem":
			if cur != nil && strings.HasPrefix(rest, "tier=") {
				cur.Tier = strings.TrimPrefix(rest, "tier=")
			}
		case "use":
			if cur != nil {
				cur.Uses = append(cur.Uses, rest)
			}
		case "ask":
			if cur != nil {
				cur.Asks = append(cur.Asks, rest)
			}
		case "arg":
			if cur == nil {
				continue
			}
			f := strings.Fields(rest)
			if len(f) < 2 {
				continue
			}
			a := ToolArg{Name: f[0], Type: f[1]}
			for _, w := range f[2:] {
				switch {
				case w == "req":
					a.Req = true
				case w == "pos":
					a.Pos = true
				case strings.HasPrefix(w, "=--"):
					a.Flag = w[1:]
				case strings.HasPrefix(w, "short=-"):
					a.Short = strings.TrimPrefix(w, "short=")
				}
			}
			cur.Args = append(cur.Args, a)
		}
	}
	return cmds, nil
}

// Synopsis is the one-line usage the model is shown: `go tool miner query file <filepath> [--from N] [--limit N]  -- doc`.
func (c *ToolCmd) Synopsis() string {
	var sb strings.Builder
	sb.WriteString(c.Bin + " " + c.Path)
	for _, a := range c.Args {
		switch {
		case a.Pos && a.Req:
			fmt.Fprintf(&sb, " <%s>", a.Name)
		case a.Pos:
			fmt.Fprintf(&sb, " [%s]", a.Name)
		case a.Type == "bool":
			fmt.Fprintf(&sb, " [%s]", a.Flag)
		default:
			fmt.Fprintf(&sb, " [%s %s]", a.Flag, strings.ToUpper(a.Type[:1]))
		}
	}
	return sb.String() + "  -- " + c.Doc
}

// ToolCall is a parsed command line.
type ToolCall struct {
	Cmd   *ToolCmd
	Pos   []string
	Flags map[string]string
	Raw   string
}

// SplitArgs is a minimal shell-like split (single/double quotes).
func SplitArgs(s string) []string {
	var out []string
	var cur strings.Builder
	q := rune(0)
	in := false
	for _, r := range s {
		switch {
		case q != 0:
			if r == q {
				q = 0
			} else {
				cur.WriteRune(r)
			}
		case r == '"' || r == '\'':
			q, in = r, true
		case r == ' ' || r == '\t':
			if in || cur.Len() > 0 {
				out = append(out, cur.String())
				cur.Reset()
				in = false
			}
		default:
			cur.WriteRune(r)
			in = true
		}
	}
	if in || cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

// ParseCall finds the first command line of the model's answer that starts with one of the tools' binaries and checks it against the
// schema. ok = syntactically valid (known command, required positionals present, only known flags, no extra positionals).
func ParseCall(cmds []*ToolCmd, answer string) (call ToolCall, ok bool, why string) {
	sorted := append([]*ToolCmd(nil), cmds...)
	sort.Slice(sorted, func(i, j int) bool { return len(sorted[i].Bin+sorted[i].Path) > len(sorted[j].Bin+sorted[j].Path) })
	for _, ln := range strings.Split(answer, "\n") {
		ln = strings.TrimSpace(strings.Trim(strings.TrimSpace(ln), "`"))
		ln = strings.TrimPrefix(ln, "$ ")
		ln = strings.TrimPrefix(ln, "<execute>")
		ln = strings.TrimSuffix(ln, "</execute>")
		ln = strings.TrimSpace(ln)
		var best *ToolCmd
		for _, c := range sorted {
			full := c.Bin + " " + c.Path
			if ln == full || strings.HasPrefix(ln, full+" ") {
				best = c
				break
			}
		}
		if best == nil {
			continue
		}
		call = ToolCall{Cmd: best, Flags: map[string]string{}, Raw: ln}
		toks := SplitArgs(strings.TrimSpace(strings.TrimPrefix(ln, best.Bin+" "+best.Path)))
		for i := 0; i < len(toks); i++ {
			t := toks[i]
			if strings.HasPrefix(t, "-") && len(t) > 1 {
				var arg *ToolArg
				for k := range best.Args {
					a := &best.Args[k]
					if a.Flag == t || (a.Short != "" && a.Short == t) {
						arg = a
					}
				}
				if arg == nil {
					return call, false, "unknown flag " + t
				}
				if arg.Type != "bool" {
					if i+1 >= len(toks) {
						return call, false, "flag without value " + t
					}
					i++
					call.Flags[arg.Flag] = toks[i]
				} else {
					call.Flags[arg.Flag] = "true"
				}
				continue
			}
			call.Pos = append(call.Pos, t)
		}
		var posArgs []ToolArg
		for _, a := range best.Args {
			if a.Pos {
				posArgs = append(posArgs, a)
			}
		}
		req := 0
		for _, a := range posArgs {
			if a.Req {
				req++
			}
		}
		if len(call.Pos) < req {
			return call, false, "missing required argument"
		}
		if len(call.Pos) > len(posArgs) && !(len(posArgs) > 0 && posArgs[len(posArgs)-1].Type == "text") {
			return call, false, "too many arguments"
		}
		return call, true, ""
	}
	return ToolCall{Raw: strings.TrimSpace(answer)}, false, "no tool command line"
}
