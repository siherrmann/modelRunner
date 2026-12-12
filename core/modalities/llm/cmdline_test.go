package llm

import (
	"sort"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/media/text/tokenmask"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mapTree is a TreeSource over a fixed list of paths.
type mapTree struct{ paths []string }

func (m mapTree) Children(path ...string) ([]string, bool) {
	prefix := strings.Join(path, "/")
	seen := map[string]bool{}
	var kids []string
	isPath := false
	for _, p := range m.paths {
		rest := p
		if prefix != "" {
			if p == prefix {
				isPath = true
				continue
			}
			if !strings.HasPrefix(p, prefix+"/") {
				continue
			}
			rest = strings.TrimPrefix(p, prefix+"/")
		}
		seg := strings.SplitN(rest, "/", 2)[0]
		if !seen[seg] {
			seen[seg] = true
			kids = append(kids, seg)
		}
	}
	sort.Strings(kids)
	return kids, isPath
}

// testVocab is every printable byte as a token, plus tokens that cross the places a
// grammar has joints.
func testVocab() (*vocabTable, []string) {
	var toks []string
	for b := 32; b < 127; b++ {
		toks = append(toks, string([]byte{byte(b)}))
	}
	toks = append(toks, "\n", " --regex", " --limit", "\"\n", "\n"+fenceMark, fenceMark, "</execute>", "go tool x", " query", " function")
	toks = append(toks, "<eos>")
	vt := newVocabTable(len(toks), func(id int32) []byte {
		if toks[id] == "<eos>" {
			return nil
		}
		return []byte(toks[id])
	})
	return vt, toks
}

func testCommands() []Command {
	files := mapTree{paths: []string{"core/agent/run.go", "core/agent/chain.go", "core/tools/tools.go", "main.go", "README.md"}}
	dirs := mapTree{paths: []string{"core", "core/agent", "core/tools"}}
	names := func() []string { return []string{"Handle", "Run", "Runner", "Step"} }
	return []Command{
		{Phrase: "go tool x query function", Slots: []Slot{{Kind: SLOT_NAME, Required: true, Names: names, Qualifier: files}}},
		{Phrase: "go tool x query search", Slots: []Slot{{Kind: SLOT_TEXT, Required: true}},
			Flags: []Flag{
				{Spellings: []string{"--regex", "-r"}},
				{Spellings: []string{"--limit"}, Value: &Slot{Kind: SLOT_INT}},
				{Spellings: []string{"--level"}, Value: &Slot{Kind: SLOT_ENUM, Values: []string{"dir", "file", "symbol"}}},
			}},
		{Phrase: "go tool x create lines", Slots: []Slot{{Kind: SLOT_PATH, Required: true, Tree: files}, {Kind: SLOT_INT, Required: true}}, Body: BODY_REQUIRED},
		{Phrase: "go tool x move file", Slots: []Slot{{Kind: SLOT_PATH, Required: true, Tree: files}, {Kind: SLOT_PATH, Required: true, Tree: dirs, Open: true}}},
		{Phrase: "go tool x list", Slots: []Slot{{Kind: SLOT_PATH, Tree: dirs}}},
	}
}

func newTestLine(t *testing.T) (*lineGrammar, []string) {
	t.Helper()
	vt, toks := testVocab()
	return newLineGrammar(testCommands(), vt), toks
}

// write feeds text into the grammar from the start.
func write(g *lineGrammar, text string) (lstate, bool) {
	return g.feedBytes(g.start(), []byte(text))
}

func mustWrite(t *testing.T, g *lineGrammar, text string) lstate {
	t.Helper()
	s, ok := write(g, text)
	require.Truef(t, ok, "%q was refused", text)
	return s
}

func refused(g *lineGrammar, text string) bool {
	_, ok := write(g, text)
	return !ok
}

func Test_lineGrammar_feed(t *testing.T) {
	t.Run("only a real command can be written", func(t *testing.T) {
		g, _ := newTestLine(t)

		mustWrite(t, g, "go tool x query function")
		assert.True(t, refused(g, "go tool x query funcion"), "a misspelt command was accepted")
		assert.False(t, !refused(g, "go tool y") || !refused(g, "ls"), "something that is not a command of the set was accepted")
	})

	t.Run("a line cannot end before its required arguments", func(t *testing.T) {
		g, _ := newTestLine(t)

		assert.True(t, refused(g, "go tool x query function\n"), "the line ended with the name still missing")
		assert.False(t, !refused(g, "go tool x query search\n") || !refused(g, "go tool x query search </execute>"), "a required text was skipped")
		s := mustWrite(t, g, "go tool x query function Run\n")
		assert.Equalf(t, stDone, s.stage, "a complete line must be done, stage %d", s.stage)
		assert.False(t, refused(g, "go tool x list\n"), "a command whose arguments are all optional must be able to end at once")
		assert.True(t, refused(g, "go tool x create lines main.go\n"), "the number of the line was skipped")
	})

	t.Run("numbers are digits", func(t *testing.T) {
		g, _ := newTestLine(t)

		mustWrite(t, g, "go tool x create lines main.go 40\n"+fenceMark)
		assert.False(t, !refused(g, "go tool x create lines main.go four\n"+fenceMark) || !refused(g, "go tool x create lines main.go 4a"), "letters were accepted where a number goes")
		assert.True(t, refused(g, "go tool x query search a --limit x"), "a flag that takes a number took a word")
		mustWrite(t, g, "go tool x query search a --limit 12\n")
	})

	t.Run("flags are the commands own and at most once", func(t *testing.T) {
		g, _ := newTestLine(t)

		mustWrite(t, g, "go tool x query search a --regex --limit 3\n")
		mustWrite(t, g, "go tool x query search a -r\n")
		mustWrite(t, g, "go tool x query search a --limit 3 --regex\n")
		assert.False(t, !refused(g, "go tool x query search a --regexp") || !refused(g, "go tool x query search a --nope"), "a flag the command does not have was written")
		assert.True(t, refused(g, "go tool x query search a --regex --regex"), "a switch was written twice")
		assert.True(t, refused(g, "go tool x query search a --limit\n"), "a flag that needs a value ended the line")
		assert.True(t, refused(g, "go tool x list --regex"), "a flag of another command was written")
	})

	t.Run("an enum takes one of its values", func(t *testing.T) {
		g, _ := newTestLine(t)

		mustWrite(t, g, "go tool x query search a --level symbol\n")
		assert.False(t, !refused(g, "go tool x query search a --level module") || !refused(g, "go tool x query search a --level sym\n"), "a value outside the enum, or a part of one, was accepted")
	})

	t.Run("paths are walked through the tree", func(t *testing.T) {
		g, _ := newTestLine(t)

		mustWrite(t, g, "go tool x create lines core/agent/run.go 3\n"+fenceMark)
		for _, bad := range []string{"core/agent/nope.go", "core/age/run.go", "cor", "core/agent/"} {
			assert.Truef(t, refused(g, "go tool x create lines "+bad+" 3\n"+fenceMark), "the path %q is not in the tree and was accepted", bad)
		}
		mustWrite(t, g, "go tool x list core/agent\n")
		mustWrite(t, g, "go tool x list core\n")
		assert.True(t, refused(g, "go tool x list core/agent/run.go"), "a file was accepted where a directory goes")
	})

	t.Run("an open path may end in a new name", func(t *testing.T) {
		g, _ := newTestLine(t)

		mustWrite(t, g, "go tool x move file main.go core/agent/renamed.go\n")
		mustWrite(t, g, "go tool x move file main.go brand-new\n")
		assert.True(t, refused(g, "go tool x move file nope.go core\n"), "the source of a move must exist")
	})

	t.Run("names are the known ones written plain or qualified", func(t *testing.T) {
		g, _ := newTestLine(t)

		mustWrite(t, g, "go tool x query function Run\n")
		mustWrite(t, g, "go tool x query function Runner\n")
		mustWrite(t, g, "go tool x query function Run.Step\n")
		mustWrite(t, g, "go tool x query function core/agent/run.go:Run\n")
		for _, bad := range []string{"Runn", "Handler", "run", "core/agent/run.go:Nope", "core/agent/missing.go:Run"} {
			assert.Truef(t, refused(g, "go tool x query function "+bad+"\n"), "the name %q does not exist and was accepted", bad)
		}
	})

	t.Run("quoted text holds spaces and ends at its quote", func(t *testing.T) {
		g, _ := newTestLine(t)
		sq := string([]byte{39})

		mustWrite(t, g, "go tool x query search \"func .*Handle(\" --regex\n")
		mustWrite(t, g, "go tool x query search "+sq+"two words"+sq+"\n")
		mustWrite(t, g, "go tool x query search \"say \\\"hi\\\"\"\n")
		assert.True(t, refused(g, "go tool x query search \"unclosed\n"), "the line ended inside a quote")
		assert.True(t, refused(g, "go tool x query search \"done\"x"), "text followed a closed quote with no space")
	})

	t.Run("a body needs its fence and nothing after it is constrained", func(t *testing.T) {
		g, _ := newTestLine(t)

		s := mustWrite(t, g, "go tool x create lines main.go 0\n"+fenceMark)
		assert.Equalf(t, stDone, s.stage, "after the fence the row is released, stage %d", s.stage)
		assert.True(t, refused(g, "go tool x create lines main.go 0 </execute>"), "a command that needs a body ended without one")
	})

	t.Run("the closing tag may follow on the same line", func(t *testing.T) {
		g, _ := newTestLine(t)

		s := mustWrite(t, g, "go tool x list</execute>")
		assert.Equalf(t, stDone, s.stage, "stage %d", s.stage)
		assert.True(t, refused(g, "go tool x list</exec>x"), "a broken closing tag was accepted")
	})

	t.Run("a phrase that starts another ends at the end of a word", func(t *testing.T) {
		vt, _ := testVocab()
		g := newLineGrammar([]Command{
			{Phrase: "go tool x update comment", Slots: []Slot{{Kind: SLOT_TEXT, Required: true}, {Kind: SLOT_TEXT, Required: true}}},
			{Phrase: "go tool x update comments", Slots: []Slot{{Kind: SLOT_TEXT, Required: true}}, Body: BODY_REQUIRED},
		}, vt)

		mustWrite(t, g, "go tool x update comment Run text\n")
		mustWrite(t, g, "go tool x update comments file.go\n"+fenceMark)
		assert.True(t, refused(g, "go tool x update comment Run\n"), "the short command needs both of its arguments")
		assert.True(t, refused(g, "go tool x update comments file.go text\n"+fenceMark), "the long command takes one argument and a body, not a second argument")
	})

	t.Run("a spelling that starts another ends at the end of a word", func(t *testing.T) {
		vt, _ := testVocab()
		g := newLineGrammar([]Command{
			{Phrase: "x refs", Slots: []Slot{{Kind: SLOT_TEXT, Required: true}},
				Flags: []Flag{{Spellings: []string{"-declaration", "-d"}}, {Spellings: []string{"-v"}}}},
		}, vt)

		mustWrite(t, g, "x refs a -d\n")
		mustWrite(t, g, "x refs a -declaration\n")
		mustWrite(t, g, "x refs a -d -v\n")
		assert.False(t, !refused(g, "x refs a -dec\n") || !refused(g, "x refs a -d -d"), "half a spelling ended a flag, or a switch was written twice")
	})
}

func Test_lineGrammar_accepts(t *testing.T) {
	t.Run("a token may cross the joints of the grammar", func(t *testing.T) {
		g, toks := newTestLine(t)
		id := func(tok string) int32 {
			for i, s := range toks {
				if s == tok {
					return int32(i)
				}
			}
			require.Failf(t, "unexpected", "no token %q", tok)
			return -1
		}

		s := mustWrite(t, g, "go tool x query search a")
		assert.True(t, g.accepts(s, id(" --regex")), "a token that is a space and a flag was refused")
		assert.False(t, g.accepts(s, id("<eos>")), "a special token ended a command line")
		s = mustWrite(t, g, "go tool x query search \"a")
		assert.True(t, g.accepts(s, id("\"\n")), "a token that closes a quote and ends the line was refused")
		s = mustWrite(t, g, "go tool x create lines main.go 4")
		assert.True(t, g.accepts(s, id("\n"+fenceMark)), "a token that ends the line and writes the fence was refused")
		assert.False(t, g.accepts(s, id("a")), "a letter went on a number")
	})
}

func Test_lineGrammar_allowed(t *testing.T) {
	t.Run("allowed lists small sets and leaves the open ones open", func(t *testing.T) {
		g, toks := newTestLine(t)
		list := func(s lstate) []string {
			var out []string
			for _, id := range g.allowed(s).tokens {
				out = append(out, toks[id])
			}
			sort.Strings(out)
			return out
		}

		s := mustWrite(t, g, "go tool x create lines main.go ")
		if got := list(s); strings.Join(got, "") != "0123456789" {
			assert.Failf(t, "unexpected", "after the path only a digit may come, got %q", got)
		}

		s = mustWrite(t, g, "go tool x query search \"a")
		if set := g.allowed(s); !set.open || set.tokens != nil {
			assert.Failf(t, "unexpected", "inside a quote anything may come: the state is open, got %+v", set)
		}

		s = mustWrite(t, g, "go tool x list cor")
		got := list(s)
		assert.Falsef(t, len(got) != 1 || got[0] != "e", "a single child leaves a single token, got %q", got)
	})
}

func TestLineAutomaton_Step(t *testing.T) {
	t.Run("walks tokens and says when the line is done", func(t *testing.T) {
		g, toks := newTestLine(t)
		a := g.newAutomaton()
		state := tokenmask.START
		ids := map[string]int32{}
		for i, s := range toks {
			ids[s] = int32(i)
		}

		for _, b := range []byte("go tool x list core\n") {
			next, ok := a.Step(state, ids[string([]byte{b})])
			require.Truef(t, ok, "byte %q refused", b)
			state = next
		}
		assert.False(t, !a.Terminal(state) || len(a.Allowed(state)) != 0, "a finished line is terminal and allows nothing")
		if _, ok := a.Step(state, ids["a"]); ok {
			assert.Fail(t, "a token was accepted after the end")
		}
		var _ OpenAutomaton = a
	})
}

func Test_newLineGrammar(t *testing.T) {
	t.Run("counts the positionals every command must write", func(t *testing.T) {
		g, _ := newTestLine(t)
		assert.Equal(t, []int{1, 1, 2, 2, 0}, g.reqEnd)
		assert.Len(t, g.cmds, 5)
		assert.NotNil(t, g.cache)
	})
	t.Run("an optional slot before a required one still counts up to the required one", func(t *testing.T) {
		g := newLineGrammar([]Command{{Phrase: "x", Slots: []Slot{{Kind: SLOT_TEXT}, {Kind: SLOT_TEXT, Required: true}, {Kind: SLOT_TEXT}}}}, &vocabTable{})
		assert.Equal(t, []int{2}, g.reqEnd)
	})
	t.Run("no commands", func(t *testing.T) {
		g := newLineGrammar(nil, &vocabTable{})
		assert.Empty(t, g.reqEnd)
	})
}

func Test_lineGrammar_start(t *testing.T) {
	g, _ := newTestLine(t)
	s := g.start()
	assert.Equal(t, stPhrase, s.stage)
	assert.Equal(t, -1, s.cmd)
	assert.Equal(t, -1, s.flag)
	assert.Empty(t, s.typed)
}

func Test_lineGrammar_canEnd(t *testing.T) {
	g, _ := newTestLine(t)
	t.Run("not before a command is known", func(t *testing.T) {
		s := g.start()
		assert.False(t, g.canEnd(&s))
	})
	t.Run("not while a required positional is missing", func(t *testing.T) {
		s := lstate{stage: stAfter, cmd: 0, slot: 0}
		assert.False(t, g.canEnd(&s))
	})
	t.Run("when all required positionals are written", func(t *testing.T) {
		s := lstate{stage: stAfter, cmd: 0, slot: 1}
		assert.True(t, g.canEnd(&s))
	})
	t.Run("a command without required arguments may end at once", func(t *testing.T) {
		s := lstate{stage: stAfter, cmd: 4}
		assert.True(t, g.canEnd(&s))
	})
	t.Run("a required flag that is still missing blocks the end", func(t *testing.T) {
		gg := newLineGrammar([]Command{{Phrase: "x", Flags: []Flag{{Spellings: []string{"-a"}, Required: true}, {Spellings: []string{"-b"}}}}}, &vocabTable{})
		s := lstate{stage: stAfter, cmd: 0}
		assert.False(t, gg.canEnd(&s))
		s.used = 1
		assert.True(t, gg.canEnd(&s))
	})
}

func Test_lineGrammar_unusedFlags(t *testing.T) {
	g, _ := newTestLine(t)
	t.Run("a fresh command with flags has some", func(t *testing.T) {
		assert.True(t, g.unusedFlags(&lstate{cmd: 1}))
	})
	t.Run("a command without flags has none", func(t *testing.T) {
		assert.False(t, g.unusedFlags(&lstate{cmd: 4}))
	})
	t.Run("all flags used", func(t *testing.T) {
		assert.False(t, g.unusedFlags(&lstate{cmd: 1, used: 0b111}))
	})
	t.Run("some flag left", func(t *testing.T) {
		assert.True(t, g.unusedFlags(&lstate{cmd: 1, used: 0b101}))
	})
	t.Run("a repeatable flag never runs out", func(t *testing.T) {
		gg := newLineGrammar([]Command{{Phrase: "x", Flags: []Flag{{Spellings: []string{"-a"}, Repeatable: true}}}}, &vocabTable{})
		assert.True(t, gg.unusedFlags(&lstate{cmd: 0, used: 1}))
	})
}

func Test_lineGrammar_flagViable(t *testing.T) {
	g, _ := newTestLine(t)
	s := &lstate{cmd: 1}
	for _, tc := range []struct {
		t    string
		want bool
	}{{"-", true}, {"--", true}, {"--reg", true}, {"--regex", true}, {"-r", true}, {"--l", true}, {"--x", false}, {"-q", false}, {"---", false}} {
		assert.Equal(t, tc.want, g.flagViable(s, tc.t), tc.t)
	}
	t.Run("a flag already written is not viable again", func(t *testing.T) {
		assert.False(t, g.flagViable(&lstate{cmd: 1, used: 0b001}, "--regex"))
		assert.True(t, g.flagViable(&lstate{cmd: 1, used: 0b001}, "--limit"))
	})
}

func Test_lineGrammar_flagLonger(t *testing.T) {
	g, _ := newTestLine(t)
	s := &lstate{cmd: 1}
	assert.True(t, g.flagLonger(s, "-"))
	assert.True(t, g.flagLonger(s, "--reg"))
	assert.False(t, g.flagLonger(s, "--regex"), "a complete spelling with nothing longer")
	assert.False(t, g.flagLonger(s, "-r"))
	t.Run("a longer spelling of a used flag does not count", func(t *testing.T) {
		gg := newLineGrammar([]Command{{Phrase: "x", Flags: []Flag{{Spellings: []string{"-d", "-declaration"}}}}}, &vocabTable{})
		assert.True(t, gg.flagLonger(&lstate{cmd: 0}, "-d"))
		assert.False(t, gg.flagLonger(&lstate{cmd: 0, used: 1}, "-d"))
	})
}

func Test_lineGrammar_endFlag(t *testing.T) {
	g, _ := newTestLine(t)
	t.Run("a switch is used up and the state goes back to after", func(t *testing.T) {
		next, ok := g.endFlag(lstate{stage: stFlag, cmd: 1, typed: "-r", flag: -1})
		require.True(t, ok)
		assert.Equal(t, stAfter, next.stage)
		assert.Equal(t, uint32(1), next.used)
		assert.Empty(t, next.typed)
	})
	t.Run("a valued flag waits for its space", func(t *testing.T) {
		next, ok := g.endFlag(lstate{stage: stFlag, cmd: 1, typed: "--limit", flag: -1})
		require.True(t, ok)
		assert.Equal(t, stFlagSpace, next.stage)
		assert.Equal(t, 1, next.flag)
		assert.Zero(t, next.used)
	})
	t.Run("an incomplete or unknown spelling does not end", func(t *testing.T) {
		_, ok := g.endFlag(lstate{stage: stFlag, cmd: 1, typed: "--lim"})
		assert.False(t, ok)
		_, ok = g.endFlag(lstate{stage: stFlag, cmd: 1, typed: "--nope"})
		assert.False(t, ok)
	})
	t.Run("a flag that was already written does not end again", func(t *testing.T) {
		_, ok := g.endFlag(lstate{stage: stFlag, cmd: 1, typed: "-r", used: 1})
		assert.False(t, ok)
	})
}

func Test_lineGrammar_feedBytes(t *testing.T) {
	g, _ := newTestLine(t)
	t.Run("an empty token is refused", func(t *testing.T) {
		_, ok := g.feedBytes(g.start(), nil)
		assert.False(t, ok)
	})
	t.Run("a legal run is accepted and advances the state", func(t *testing.T) {
		s, ok := g.feedBytes(g.start(), []byte("go tool x list"))
		require.True(t, ok)
		assert.Equal(t, 4, s.cmd)
	})
	t.Run("an illegal byte refuses the whole token", func(t *testing.T) {
		_, ok := g.feedBytes(g.start(), []byte("go tool x lisX"))
		assert.False(t, ok)
	})
}

func Test_lineGrammar_firstBytes(t *testing.T) {
	g, _ := newTestLine(t)
	t.Run("at the start only the first letter of the phrases", func(t *testing.T) {
		mask, count := g.firstBytes(g.start())
		assert.Equal(t, 1, count)
		assert.True(t, mask['g'])
	})
	t.Run("only digits after a path that wants a number", func(t *testing.T) {
		s := mustWrite(t, g, "go tool x create lines main.go ")
		mask, count := g.firstBytes(s)
		assert.Equal(t, 10, count)
		for b := byte(48); b <= 57; b++ {
			assert.True(t, mask[b])
		}
	})
	t.Run("inside a quote nearly every byte may come", func(t *testing.T) {
		s := mustWrite(t, g, "go tool x query search \"a")
		_, count := g.firstBytes(s)
		assert.Greater(t, count, maxOpenBytes)
	})
}

func Test_lineGrammar_newAutomaton(t *testing.T) {
	g, _ := newTestLine(t)
	a := g.newAutomaton()
	require.NotNil(t, a)
	assert.Same(t, g, a.g)
	require.Len(t, a.states, 1)
	assert.Equal(t, g.start(), a.states[0])
	assert.Equal(t, tokenmask.State(0), a.index[a.states[0].key()])
}

func Test_newValue(t *testing.T) {
	files := mapTree{paths: []string{"core/agent/run.go", "main.go", "README.md"}}
	t.Run("text keeps its slot", func(t *testing.T) {
		slot := &Slot{Kind: SLOT_TEXT}
		assert.Same(t, slot, newValue(slot).slot)
	})
	t.Run("a path without a tree degrades to free text", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_PATH})
		assert.Equal(t, SLOT_TEXT, v.slot.Kind)
	})
	t.Run("a path lists the sorted children of the root", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_PATH, Tree: files})
		assert.Equal(t, []string{"README.md", "core", "main.go"}, v.kids)
		assert.False(t, v.isPath)
		assert.False(t, v.free)
	})
	t.Run("a path over an empty tree is free", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_PATH, Tree: mapTree{}})
		assert.True(t, v.free)
	})
	t.Run("a name without a source degrades to free text", func(t *testing.T) {
		assert.Equal(t, SLOT_TEXT, newValue(&Slot{Kind: SLOT_NAME}).slot.Kind)
	})
	t.Run("a name source that is empty degrades to free text", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_NAME, Names: func() []string { return nil }})
		assert.Equal(t, SLOT_TEXT, v.slot.Kind)
	})
	t.Run("names are sorted into a copy", func(t *testing.T) {
		src := []string{"b", "c", "a"}
		v := newValue(&Slot{Kind: SLOT_NAME, Names: func() []string { return src }})
		assert.Equal(t, []string{"a", "b", "c"}, v.names)
		assert.Equal(t, []string{"b", "c", "a"}, src, "the callers slice is left alone")
		assert.Equal(t, 0, v.lo)
		assert.Equal(t, 3, v.hi)
	})
	t.Run("a qualifier tree becomes a nested path value", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_NAME, Names: func() []string { return []string{"a"} }, Qualifier: files})
		require.NotNil(t, v.q)
		assert.Equal(t, SLOT_PATH, v.q.slot.Kind)
	})
	t.Run("an empty qualifier tree is dropped", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_NAME, Names: func() []string { return []string{"a"} }, Qualifier: mapTree{}})
		assert.Nil(t, v.q)
	})
}

func Test_prefixRange(t *testing.T) {
	list := []string{"a", "ab", "b", "bc", "c"}
	for _, tc := range []struct {
		p      string
		lo, hi int
	}{{"b", 2, 4}, {"", 0, 5}, {"z", 5, 5}, {"ab", 1, 2}, {"0", 0, 0}, {"bcd", 4, 4}} {
		lo, hi := prefixRange(list, tc.p)
		assert.Equal(t, [2]int{tc.lo, tc.hi}, [2]int{lo, hi}, "prefix %q", tc.p)
	}
	lo, hi := prefixRange(nil, "a")
	assert.Equal(t, [2]int{0, 0}, [2]int{lo, hi})
}

func Test_wordByte(t *testing.T) {
	for _, b := range []byte{'a', 'Z', '0', '/', '.', '-', '_', ':'} {
		assert.True(t, wordByte(b), "%q", b)
	}
	for _, b := range []byte{bSpace, bNL, bTab, bLT, bDQuote, bSQuote} {
		assert.False(t, wordByte(b), "%d", b)
	}
}

func Test_feedValue(t *testing.T) {
	t.Run("int takes digits only", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_INT})
		v, ok := feedValue(v, '4')
		require.True(t, ok)
		v, ok = feedValue(v, '2')
		require.True(t, ok)
		assert.Equal(t, 2, v.n)
		_, ok = feedValue(v, 'x')
		assert.False(t, ok)
	})
	t.Run("enum follows the prefixes of its values", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_ENUM, Values: []string{"dir", "file"}})
		v, ok := feedValue(v, 'd')
		require.True(t, ok)
		assert.Equal(t, "d", v.buf)
		_, ok = feedValue(v, 'x')
		assert.False(t, ok)
		_, ok = feedValue(newValue(&Slot{Kind: SLOT_ENUM, Values: []string{"dir"}}), 'z')
		assert.False(t, ok)
	})
	t.Run("text, path and name are delegated", func(t *testing.T) {
		v, ok := feedValue(newValue(&Slot{Kind: SLOT_TEXT}), 'a')
		require.True(t, ok)
		assert.Equal(t, 1, v.n)
		p, ok := feedValue(newValue(&Slot{Kind: SLOT_PATH, Tree: mapTree{paths: []string{"core"}}}), 'c')
		require.True(t, ok)
		assert.Equal(t, "c", p.buf)
		n, ok := feedValue(newValue(&Slot{Kind: SLOT_NAME, Names: func() []string { return []string{"Run"} }}), 'R')
		require.True(t, ok)
		assert.Equal(t, "R", n.buf)
	})
}

func Test_feedText(t *testing.T) {
	text := func() value { return newValue(&Slot{Kind: SLOT_TEXT}) }
	t.Run("a bare word ends at a space", func(t *testing.T) {
		v, ok := feedText(text(), 'a')
		require.True(t, ok)
		v, ok = feedText(v, 'b')
		require.True(t, ok)
		assert.Equal(t, 2, v.n)
		_, ok = feedText(v, ' ')
		assert.False(t, ok)
	})
	t.Run("a value cannot start with a separator", func(t *testing.T) {
		for _, b := range []byte{bSpace, bNL, bTab, bLT} {
			_, ok := feedText(text(), b)
			assert.False(t, ok, "%d", b)
		}
	})
	t.Run("quotes hold spaces until the closing quote", func(t *testing.T) {
		v := text()
		for _, b := range []byte("\"a b") {
			var ok bool
			v, ok = feedText(v, b)
			require.True(t, ok)
		}
		assert.False(t, v.closed)
		v, ok := feedText(v, '"')
		require.True(t, ok)
		assert.True(t, v.closed)
		_, ok = feedText(v, 'x')
		assert.False(t, ok, "nothing follows the closing quote")
	})
	t.Run("a backslash escapes the next byte", func(t *testing.T) {
		v := text()
		for _, b := range []byte("\"a\\") {
			v, _ = feedText(v, b)
		}
		assert.True(t, v.esc)
		v, ok := feedText(v, '"')
		require.True(t, ok)
		assert.False(t, v.closed, "the escaped quote does not close")
		assert.False(t, v.esc)
	})
	t.Run("a newline inside quotes is refused", func(t *testing.T) {
		v, _ := feedText(text(), '"')
		_, ok := feedText(v, bNL)
		assert.False(t, ok)
	})
	t.Run("single quotes work like double quotes", func(t *testing.T) {
		v, ok := feedText(text(), bSQuote)
		require.True(t, ok)
		assert.Equal(t, bSQuote, v.quote)
	})
}

func Test_feedPath(t *testing.T) {
	tree := mapTree{paths: []string{"core/agent/run.go", "core/tools/tools.go", "main.go"}}
	feedAll := func(v value, s string) (value, bool) {
		for i := 0; i < len(s); i++ {
			var ok bool
			if v, ok = feedPath(v, s[i]); !ok {
				return v, false
			}
		}
		return v, true
	}
	path := func(open bool) value { return newValue(&Slot{Kind: SLOT_PATH, Tree: tree, Open: open}) }
	t.Run("walks segments through the tree", func(t *testing.T) {
		v, ok := feedAll(path(false), "core/agent/run.go")
		require.True(t, ok)
		assert.Equal(t, []string{"core", "agent"}, v.segs)
		assert.Equal(t, "run.go", v.buf)
	})
	t.Run("refuses a segment that is not in the tree", func(t *testing.T) {
		_, ok := feedAll(path(false), "core/nope")
		assert.False(t, ok)
	})
	t.Run("refuses a separator before any segment and after an unknown one", func(t *testing.T) {
		_, ok := feedPath(path(false), '/')
		assert.False(t, ok)
		_, ok = feedAll(path(false), "cor/")
		assert.False(t, ok)
	})
	t.Run("an open path leaves the set at the last segment and is free from then on", func(t *testing.T) {
		v, ok := feedAll(path(true), "core/agent/brand-new.go")
		require.True(t, ok)
		assert.True(t, v.free)
		_, ok = feedPath(v, ' ')
		assert.False(t, ok, "even a free path ends at a space")
	})
	t.Run("a path may not descend into a leaf unless open", func(t *testing.T) {
		_, ok := feedAll(path(false), "main.go/")
		assert.False(t, ok)
	})
	t.Run("a custom separator replaces the slash", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_PATH, Tree: tree, Sep: "."})
		_, ok := feedAll(v, "core.agent")
		assert.True(t, ok)
		_, ok = feedAll(v, "core/agent")
		assert.False(t, ok)
	})
}

func Test_feedName(t *testing.T) {
	names := func() []string { return []string{"Handle", "Run", "Runner", "Step"} }
	files := mapTree{paths: []string{"core/run.go"}}
	name := func() value { return newValue(&Slot{Kind: SLOT_NAME, Names: names, Qualifier: files}) }
	feedAll := func(v value, s string) (value, bool) {
		for i := 0; i < len(s); i++ {
			var ok bool
			if v, ok = feedName(v, s[i]); !ok {
				return v, false
			}
		}
		return v, true
	}
	t.Run("follows the prefixes of the names", func(t *testing.T) {
		v, ok := feedAll(name(), "Run")
		require.True(t, ok)
		assert.Equal(t, 2, v.hi-v.lo, "Run and Runner remain")
	})
	t.Run("refuses letters that start no name", func(t *testing.T) {
		_, ok := feedAll(name(), "Rx")
		assert.False(t, ok)
	})
	t.Run("a dot after a complete name starts the member", func(t *testing.T) {
		v, ok := feedAll(name(), "Run.St")
		require.True(t, ok)
		assert.Equal(t, uint8(2), v.phase)
		assert.Equal(t, "St", v.buf)
	})
	t.Run("a dot after an incomplete name is refused", func(t *testing.T) {
		_, ok := feedAll(name(), "Ru.")
		assert.False(t, ok)
	})
	t.Run("a colon after a complete file path starts the name", func(t *testing.T) {
		v, ok := feedAll(name(), "core/run.go:Ha")
		require.True(t, ok)
		assert.Equal(t, uint8(3), v.phase)
		assert.Nil(t, v.q)
	})
	t.Run("a colon after an incomplete file path is refused", func(t *testing.T) {
		_, ok := feedAll(name(), "core/ru:")
		assert.False(t, ok)
	})
	t.Run("a free name accepts word bytes and ends at a space", func(t *testing.T) {
		v := value{slot: &Slot{Kind: SLOT_NAME}, free: true}
		v, ok := feedName(v, 'x')
		require.True(t, ok)
		assert.Equal(t, 1, v.n)
		_, ok = feedName(v, ' ')
		assert.False(t, ok)
	})
}

func Test_hasName(t *testing.T) {
	names := []string{"Handle", "Run", "Runner"}
	assert.True(t, hasName(names, "Run"))
	assert.True(t, hasName(names, "Handle"))
	assert.False(t, hasName(names, "Ru"))
	assert.False(t, hasName(names, "Zed"))
	assert.False(t, hasName(nil, "Run"))
}

func Test_canEndValue(t *testing.T) {
	tree := mapTree{paths: []string{"core/agent/run.go", "main.go"}}
	t.Run("int needs a digit", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_INT})
		assert.False(t, canEndValue(v))
		v, _ = feedValue(v, '7')
		assert.True(t, canEndValue(v))
	})
	t.Run("enum needs a whole value", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_ENUM, Values: []string{"dir", "directory"}})
		v, _ = feedValue(v, 'd')
		assert.False(t, canEndValue(v))
		for _, b := range []byte("ir") {
			v, _ = feedValue(v, b)
		}
		assert.True(t, canEndValue(v))
	})
	t.Run("text: a bare word with a byte, a quote only when closed", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_TEXT})
		assert.False(t, canEndValue(v))
		w, _ := feedValue(v, 'a')
		assert.True(t, canEndValue(w))
		q, _ := feedValue(v, '"')
		assert.False(t, canEndValue(q))
		q, _ = feedValue(q, '"')
		assert.True(t, canEndValue(q))
	})
	t.Run("path: only at a member", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_PATH, Tree: tree})
		assert.False(t, canEndValue(v), "nothing written")
		for _, b := range []byte("main.go") {
			v, _ = feedValue(v, b)
		}
		assert.True(t, canEndValue(v))
		w := newValue(&Slot{Kind: SLOT_PATH, Tree: tree})
		for _, b := range []byte("core") {
			w, _ = feedValue(w, b)
		}
		assert.False(t, canEndValue(w), "a directory is a branch, not a member")
	})
	t.Run("path: a free tail needs a byte", func(t *testing.T) {
		assert.False(t, canEndValue(value{slot: &Slot{Kind: SLOT_PATH}, free: true}))
		assert.True(t, canEndValue(value{slot: &Slot{Kind: SLOT_PATH}, free: true, n: 1}))
	})
	t.Run("name: only a complete name", func(t *testing.T) {
		v := newValue(&Slot{Kind: SLOT_NAME, Names: func() []string { return []string{"Run", "Runner"} }})
		for _, b := range []byte("Run") {
			v, _ = feedValue(v, b)
		}
		assert.True(t, canEndValue(v))
		w := newValue(&Slot{Kind: SLOT_NAME, Names: func() []string { return []string{"Run"} }})
		w, _ = feedValue(w, 'R')
		assert.False(t, canEndValue(w))
		assert.False(t, canEndValue(value{slot: &Slot{Kind: SLOT_NAME}, free: true}))
		assert.True(t, canEndValue(value{slot: &Slot{Kind: SLOT_NAME}, free: true, n: 2}))
	})
}

func Test_lstate_key(t *testing.T) {
	g, _ := newTestLine(t)
	t.Run("equal states have equal keys", func(t *testing.T) {
		a := mustWrite(t, g, "go tool x query search ab")
		b := mustWrite(t, g, "go tool x query search ab")
		assert.Equal(t, a.key(), b.key())
	})
	t.Run("every part of the state is in the key", func(t *testing.T) {
		base := lstate{stage: stAfter, cmd: 1, typed: "x", slot: 1, used: 1, flag: 1, prog: 1}
		variants := []lstate{base}
		for i := 0; i < 7; i++ {
			v := base
			switch i {
			case 0:
				v.stage = stSpace
			case 1:
				v.cmd = 2
			case 2:
				v.typed = "y"
			case 3:
				v.slot = 2
			case 4:
				v.used = 2
			case 5:
				v.flag = 2
			case 6:
				v.prog = 2
			}
			variants = append(variants, v)
		}
		seen := map[string]bool{}
		for _, v := range variants {
			seen[v.key()] = true
		}
		assert.Len(t, seen, len(variants))
	})
	t.Run("a value in progress changes the key", func(t *testing.T) {
		a := mustWrite(t, g, "go tool x query search a")
		b := mustWrite(t, g, "go tool x query search ab")
		assert.NotEqual(t, a.key(), b.key())
	})
	t.Run("no value means no value part", func(t *testing.T) {
		s := lstate{cmd: 1}
		assert.Equal(t, "0:1::0:0:0:0", s.key())
	})
}

func Test_value_writeKey(t *testing.T) {
	render := func(v value) string {
		var sb strings.Builder
		v.writeKey(&sb)
		return sb.String()
	}
	t.Run("renders every field", func(t *testing.T) {
		v := value{n: 3, quote: '"', esc: true, closed: true, free: true, buf: "ab", segs: []string{"x", "y"}, lo: 1, hi: 2, phase: 3}
		assert.Equal(t, "3|\"ecf|ab|x/y|1,2,3", render(v))
	})
	t.Run("flags that are off are left out", func(t *testing.T) {
		assert.Equal(t, "0|\x00|||0,0,0", render(value{}))
	})
	t.Run("a qualifier is nested", func(t *testing.T) {
		q := value{n: 1}
		v := value{q: &q}
		assert.Equal(t, render(value{})+"|"+render(q), render(v))
	})
	t.Run("different values give different keys", func(t *testing.T) {
		assert.NotEqual(t, render(value{buf: "a"}), render(value{buf: "b"}))
		assert.NotEqual(t, render(value{lo: 1}), render(value{hi: 1}))
	})
}

func Test_newVocabTable(t *testing.T) {
	toks := []string{"a", "ab", "", "b", "ac"}
	vt := newVocabTable(len(toks), func(id int32) []byte { return []byte(toks[id]) })
	t.Run("keeps the bytes of every token", func(t *testing.T) {
		require.Len(t, vt.bytes, 5)
		assert.Equal(t, []byte("ab"), vt.bytes[1])
	})
	t.Run("a token that writes nothing is not in the table", func(t *testing.T) {
		assert.Nil(t, vt.bytes[2])
		for b := range vt.byFirst {
			assert.NotContains(t, vt.byFirst[b], int32(2))
		}
	})
	t.Run("tokens are indexed by their first byte in id order", func(t *testing.T) {
		assert.Equal(t, []int32{0, 1, 4}, vt.byFirst['a'])
		assert.Equal(t, []int32{3}, vt.byFirst['b'])
		assert.Empty(t, vt.byFirst['c'])
	})
	t.Run("an empty vocabulary", func(t *testing.T) {
		empty := newVocabTable(0, func(int32) []byte { return []byte("x") })
		assert.Empty(t, empty.bytes)
	})
}

func TestLineAutomaton_Allowed(t *testing.T) {
	g, toks := newTestLine(t)
	a := g.newAutomaton()
	t.Run("lists the tokens that may start a line", func(t *testing.T) {
		var got []string
		for _, id := range a.Allowed(tokenmask.START) {
			got = append(got, toks[id])
		}
		assert.ElementsMatch(t, []string{"g", "go tool x"}, got)
	})
	t.Run("an open state lists nothing", func(t *testing.T) {
		state := stepAll(t, a, toks, "go tool x query search \"a")
		assert.Nil(t, a.Allowed(state))
	})
}

func TestLineAutomaton_Open(t *testing.T) {
	g, toks := newTestLine(t)
	a := g.newAutomaton()
	assert.False(t, a.Open(tokenmask.START))
	assert.True(t, a.Open(stepAll(t, a, toks, "go tool x query search \"a")), "inside a quote")
	assert.False(t, a.Open(stepAll(t, a, toks, "go tool x create lines main.go ")), "only digits")
}

func TestLineAutomaton_Accepts(t *testing.T) {
	g, toks := newTestLine(t)
	a := g.newAutomaton()
	idOf := func(s string) int32 {
		for i, tk := range toks {
			if tk == s {
				return int32(i)
			}
		}
		require.Failf(t, "no token", "%q", s)
		return -1
	}
	assert.True(t, a.Accepts(tokenmask.START, idOf("g")))
	assert.False(t, a.Accepts(tokenmask.START, idOf("x")))
	assert.False(t, a.Accepts(tokenmask.START, -1), "negative ids are refused")
	assert.False(t, a.Accepts(tokenmask.START, int32(len(toks))), "ids past the vocabulary are refused")
	assert.False(t, a.Accepts(tokenmask.START, idOf("<eos>")), "a token without bytes is refused")
}

func TestLineAutomaton_Terminal(t *testing.T) {
	g, toks := newTestLine(t)
	a := g.newAutomaton()
	assert.False(t, a.Terminal(tokenmask.START))
	assert.False(t, a.Terminal(stepAll(t, a, toks, "go tool x list")))
	assert.True(t, a.Terminal(stepAll(t, a, toks, "go tool x list\n")))
	assert.True(t, a.Terminal(stepAll(t, a, toks, "go tool x list</execute>")))
}

// stepAll walks text through the automaton one byte-token at a time.
func stepAll(t *testing.T, a *LineAutomaton, toks []string, text string) tokenmask.State {
	t.Helper()
	ids := map[string]int32{}
	for i, s := range toks {
		ids[s] = int32(i)
	}
	state := tokenmask.START
	for i := 0; i < len(text); i++ {
		next, ok := a.Step(state, ids[text[i:i+1]])
		require.Truef(t, ok, "byte %q at %d refused", text[i], i)
		state = next
	}
	return state
}

func TestCheckLine(t *testing.T) {
	cmds := testCommands()
	t.Run("a complete line is accepted in full", func(t *testing.T) {
		line := "go tool x query search \"two words\" --regex\n"
		n, ok := CheckLine(cmds, line)
		assert.True(t, ok)
		assert.Equal(t, len(line), n)
	})
	t.Run("the closing tag ends a line too", func(t *testing.T) {
		n, ok := CheckLine(cmds, "go tool x list</execute>")
		assert.True(t, ok)
		assert.Equal(t, len("go tool x list</execute>"), n)
	})
	t.Run("a body command needs its fence", func(t *testing.T) {
		_, ok := CheckLine(cmds, "go tool x create lines main.go 3\n")
		assert.False(t, ok)
		_, ok = CheckLine(cmds, "go tool x create lines main.go 3\n"+fenceMark)
		assert.True(t, ok)
	})
	t.Run("reports the offset of the first refused byte", func(t *testing.T) {
		n, ok := CheckLine(cmds, "go tool x query funcion")
		assert.False(t, ok)
		assert.Equal(t, len("go tool x query func"), n)
	})
	t.Run("an incomplete line is accepted so far but not done", func(t *testing.T) {
		text := "go tool x query search"
		n, ok := CheckLine(cmds, text)
		assert.False(t, ok)
		assert.Equal(t, len(text), n)
	})
	t.Run("empty text and no commands", func(t *testing.T) {
		n, ok := CheckLine(cmds, "")
		assert.False(t, ok)
		assert.Zero(t, n)
		n, ok = CheckLine(nil, "ls")
		assert.False(t, ok)
		assert.Zero(t, n)
	})
}
