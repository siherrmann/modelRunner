package llm

import (
	"errors"
	"sort"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/media/text/tokenmask"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// wordVocab is a stand-in tokenizer: one token per whitespace-separated word.
// Enough to exercise every decision the Constrainer makes, without a model.
type wordVocab struct{ ids map[string]int }

func newWordVocab() *wordVocab { return &wordVocab{ids: map[string]int{}} }

func (v *wordVocab) Tokenize(text string) []int {
	var out []int
	for _, word := range strings.Fields(text) {
		id, seen := v.ids[word]
		if !seen {
			id = len(v.ids) + 1
			v.ids[word] = id
		}
		out = append(out, id)
	}
	return out
}

func (v *wordVocab) id(word string) int32 { return int32(v.ids[word]) }

// phraseAutomaton is a trie over the token sequences of a few phrases: the smallest
// Automaton that gives a Constrainer something to walk.
type phraseAutomaton struct {
	next    []map[int32]tokenmask.State
	allowed [][]int32
	end     []bool
}

func compile(t testing.TB, vocab *wordVocab, phrases ...string) *phraseAutomaton {
	t.Helper()
	a := &phraseAutomaton{next: []map[int32]tokenmask.State{{}}, end: []bool{false}}
	for _, phrase := range phrases {
		state := tokenmask.START
		for _, token := range vocab.Tokenize(phrase) {
			child, ok := a.next[state][int32(token)]
			if !ok {
				child = tokenmask.State(len(a.next))
				a.next = append(a.next, map[int32]tokenmask.State{})
				a.end = append(a.end, false)
				a.next[state][int32(token)] = child
			}
			state = child
		}
		a.end[state] = true
	}
	a.allowed = make([][]int32, len(a.next))
	for s, m := range a.next {
		for token := range m {
			a.allowed[s] = append(a.allowed[s], token)
		}
		sort.Slice(a.allowed[s], func(i, j int) bool { return a.allowed[s][i] < a.allowed[s][j] })
	}
	return a
}

func (a *phraseAutomaton) Allowed(s tokenmask.State) []int32 { return a.allowed[s] }
func (a *phraseAutomaton) Terminal(s tokenmask.State) bool   { return a.end[s] }
func (a *phraseAutomaton) Step(s tokenmask.State, token int32) (tokenmask.State, bool) {
	next, ok := a.next[s][token]
	return next, ok
}

// TODO: add comment
func walkTo(c *Constrainer, vocab *wordVocab, b int, phrase string) {
	for _, token := range vocab.Tokenize(phrase) {
		c.Advance(b, int32(token))
	}
}

func containsToken(set []int32, token int32) bool {
	for _, t := range set {
		if t == token {
			return true
		}
	}
	return false
}

// charVocab is a stand-in tokenizer: one token per rune. wordVocab (used by
// every other test in this file) tokenizes whitespace-separated words,
// which would turn a whole path segment into one opaque token -- not enough
// to prove a tree-shaped grammar's per-character masking actually reaches
// the real Constrainer plumbing.
type charVocab struct{ ids map[rune]int }

func newCharVocab() *charVocab { return &charVocab{ids: map[rune]int{}} }

func (v *charVocab) Tokenize(s string) []int {
	out := make([]int, 0, len(s))
	for _, r := range s {
		id, seen := v.ids[r]
		if !seen {
			id = len(v.ids) + 1
			v.ids[r] = id
		}
		out = append(out, id)
	}
	return out
}

func (v *charVocab) id(r rune) int32 { return int32(v.ids[r]) }

// pathTree is a minimal tokenmask.TreeSource built from a fixed value list,
// enough to drive tokenmask.SegmentedAutomaton without depending on
// toolWriter's real PathTree.
type pathTree struct{ root *pathNode }

type pathNode struct {
	children map[string]*pathNode
	isPath   bool
}

func newPathTree(values ...string) *pathTree {
	root := &pathNode{children: map[string]*pathNode{}}
	for _, value := range values {
		node := root
		for _, segment := range strings.Split(value, "/") {
			child, ok := node.children[segment]
			if !ok {
				child = &pathNode{children: map[string]*pathNode{}}
				node.children[segment] = child
			}
			node = child
		}
		node.isPath = true
	}
	return &pathTree{root: root}
}

func (p *pathTree) Children(path ...string) ([]string, bool) {
	node := p.root
	for _, segment := range path {
		child, ok := node.children[segment]
		if !ok {
			return nil, false
		}
		node = child
	}
	names := make([]string, 0, len(node.children))
	for name := range node.children {
		names = append(names, name)
	}
	sort.Strings(names)
	return names, node.isPath
}

func TestConstrainer_Active(t *testing.T) {
	// TODO: add comment
	t.Run("a nil constrainer is inert", func(t *testing.T) {
		var c *Constrainer

		assert.False(t, c.Active(), "a nil constrainer must not be active")
		if _, constrained := c.Pick(0, nil, nil); constrained {
			assert.Fail(t, "a nil constrainer must not claim a pick")
		}
		assert.False(t, c.Gather(backend.DriverContext{}, nil, nil, 0), "a nil constrainer must not claim a gather")
		c.Step()
		c.Advance(0, 1)
		c.Close(backend.DriverContext{})
		assert.Equal(t, (ConstrainStats{}), c.Stats(), "a nil constrainer must report no statistics")
	})

	// TODO: add comment
	t.Run("active tracks every row", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "cmd a")

		c := NewConstrainerFor([]tokenmask.Automaton{dfa, dfa}, 8)
		walkTo(c, vocab, 0, "cmd a")
		assert.True(t, c.Active(), "one row still has a grammar to finish")
		walkTo(c, vocab, 1, "cmd a")
		assert.False(t, c.Active(), "every row is done")
	})
}

func TestNewConstrainerFor(t *testing.T) {
	// TODO: add comment
	t.Run("no grammars is nil", func(t *testing.T) {
		if c := NewConstrainerFor(nil, 8); c != nil {
			assert.Fail(t, "no grammars should produce a nil constrainer")
		}
		if c := NewConstrainerFor([]tokenmask.Automaton{nil, nil}, 8); c != nil {
			assert.Fail(t, "all-unconstrained rows should produce a nil constrainer")
		}
	})

	// TODO: add comment
	t.Run("untriggered constrainer still constrains immediately", func(t *testing.T) {
		dfa := compile(t, newWordVocab(), "miner list")
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 8)

		assert.True(t, c.Active(), "an untriggered row constrains from the start")
		c.Observe(0, "<x>")
		assert.Equal(t, 0, c.Stats().Triggered, "Observe must do nothing without a trigger")
	})
}

func TestConstrainer_Pick(t *testing.T) {
	// TODO: add comment
	t.Run("mixed batch holds different grammars per row", func(t *testing.T) {
		vocab := newWordVocab()
		miner := compile(t, vocab, "miner query node", "miner query callers")
		git := compile(t, vocab, "git commit", "git remote add")

		c := NewConstrainerFor([]tokenmask.Automaton{miner, nil, git}, 8)
		require.NotEqual(t, nil, c, "a mixed batch should produce a constrainer")

		// the device sampler picks the token; the constrainer advances each row's own automaton
		c.Accept(0, vocab.id("miner"))
		c.Accept(2, vocab.id("git"))
		assert.Contains(t, miner.Allowed(c.seqs[0].state), vocab.id("query"), "row 0 follows the miner grammar")
		assert.Contains(t, git.Allowed(c.seqs[2].state), vocab.id("commit"), "row 2 follows the git grammar")

		if _, constrained := c.Pick(1, []int32{99}, []float32{1}); constrained {
			assert.Fail(t, "row 1 has no grammar and must decode normally")
		}
	})

	// TODO: add comment
	t.Run("a device pick advances the row and counts as gathered", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "cmd a", "cmd b", "cmd c")

		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 8)
		walkTo(c, vocab, 0, "cmd")

		allowed := dfa.Allowed(c.seqs[0].state)
		require.Equalf(t, 3, len(allowed), "allowed = %v, want three", allowed)
		c.Accept(0, allowed[1])
		assert.Falsef(t, c.Stats().GatheredRows != 1 || c.Stats().DegradedPicks != 0, "stats = %+v, want one gathered row and no degradation", c.Stats())
		assert.False(t, c.seqs[0].active, "the grammar is complete after the command's last token")
	})

	// TODO: add comment
	t.Run("pick falls back to candidates", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "cmd a", "cmd b", "cmd c")

		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 8)
		walkTo(c, vocab, 0, "cmd")
		allowed := dfa.Allowed(c.seqs[0].state)

		token, constrained := c.Pick(0, []int32{999, allowed[2]}, []float32{9, 8})
		assert.Falsef(t, !constrained || token != allowed[2], "picked %d, want %d", token, allowed[2])
		assert.Equal(t, 0, c.Stats().DegradedPicks, "an informed fallback is not degraded")

		c2 := NewConstrainerFor([]tokenmask.Automaton{dfa}, 8)
		walkTo(c2, vocab, 0, "cmd")
		token, constrained = c2.Pick(0, []int32{998, 999}, []float32{9, 8})
		require.True(t, constrained, "still constrained")
		assert.Truef(t, containsToken(allowed, token), "picked %d, which is not legal", token)
		assert.Equalf(t, 1, c2.Stats().DegradedPicks, "DegradedPicks = %d, want 1", c2.Stats().DegradedPicks)
	})

	// TODO: add comment
	t.Run("width overflow falls back rather than truncating", func(t *testing.T) {
		vocab := newWordVocab()
		var phrases []string
		for _, word := range strings.Fields("a b c d e f g h") {
			phrases = append(phrases, "cmd "+word)
		}
		dfa := compile(t, vocab, phrases...)

		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 2)
		walkTo(c, vocab, 0, "cmd")

		allowed := dfa.Allowed(c.seqs[0].state)
		require.Falsef(t, len(allowed) <= 2, "expected more continuations than the width, got %d", len(allowed))

		token, constrained := c.Pick(0, []int32{allowed[3]}, []float32{1})
		assert.Falsef(t, !constrained || token != allowed[3], "picked %d, want the legal candidate %d", token, allowed[3])
		assert.Equal(t, 0, c.Stats().GatheredRows, "an over-wide state must not claim a gathered pick")
	})

	// TODO: add comment
	t.Run("pick does not allocate", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "cmd a", "cmd b", "cmd c")

		candIdx := []int32{999, 998}
		candVals := []float32{9, 8}

		if n := testing.AllocsPerRun(100, func() {
			c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 8)
			c.seqs[0].state = tokenmask.START
			_, _ = c.Pick(0, candIdx, candVals)
		}); n > 4 {
			assert.Failf(t, "unexpected", "a pick allocated %v times, want only the constructor's buffers", n)
		}

		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 8)
		walkTo(c, vocab, 0, "cmd")
		if n := testing.AllocsPerRun(100, func() {
			c.seqs[0].active = true
			_, _ = c.Pick(0, candIdx, candVals)
		}); n != 0 {
			assert.Failf(t, "unexpected", "Pick allocated %v times on an established constrainer", n)
		}
	})
}

func TestConstrainer_Advance(t *testing.T) {
	// TODO: add comment
	t.Run("rows advance independently", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "miner query node", "miner query callers", "miner list")

		c := NewConstrainerFor([]tokenmask.Automaton{dfa, dfa}, 8)
		walkTo(c, vocab, 0, "miner query")

		if got := len(dfa.Allowed(c.seqs[0].state)); got != 2 {
			assert.Failf(t, "unexpected", "row 0 should have query's two continuations, got %d", got)
		}
		if got := len(dfa.Allowed(c.seqs[1].state)); got != 1 {
			assert.Failf(t, "unexpected", "row 1 should still be at the start, got %d continuations", got)
		}
	})

	// TODO: add comment
	t.Run("row is released at the end", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "cmd a")

		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 8)
		walkTo(c, vocab, 0, "cmd a")

		assert.False(t, c.Active(), "a completed phrase should release the row")
		assert.Equalf(t, 1, c.Stats().Released, "Released = %d, want 1", c.Stats().Released)
		if _, constrained := c.Pick(0, nil, nil); constrained {
			assert.Fail(t, "a released row must decode normally")
		}
	})

	// TODO: add comment
	t.Run("unexpected token releases and counts", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "cmd a")

		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 8)
		c.Advance(0, 4242)

		assert.False(t, c.Active(), "an illegal token should release the row")
		assert.Equalf(t, 1, c.Stats().Rejected, "Rejected = %d, want 1", c.Stats().Rejected)
	})
}

func TestNewTriggeredConstrainerFor(t *testing.T) {
	// TODO: add comment
	t.Run("triggered constrainer waits for its tag", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "miner query node", "miner list")

		c := NewTriggeredConstrainerFor([]tokenmask.Automaton{dfa}, 8, "<x>")
		require.NotEqual(t, nil, c, "a triggered constrainer should exist")

		assert.False(t, c.Active(), "a triggered row must not constrain before its tag")
		assert.True(t, c.Watching(), "a dormant row must still be watched")
		if _, constrained := c.Pick(0, []int32{99}, []float32{1}); constrained {
			assert.Fail(t, "prose must decode freely")
		}

		c.Observe(0, "I will read ")
		c.Observe(0, "the file")
		assert.False(t, c.Active(), "prose must not trigger the grammar")

		c.Observe(0, "<")
		c.Observe(0, "x")
		c.Observe(0, ">")

		require.True(t, c.Active(), "the opening tag should have armed the grammar")
		assert.Equalf(t, 1, c.Stats().Triggered, "Triggered = %d, want 1", c.Stats().Triggered)

		allowed := dfa.Allowed(c.seqs[0].state)
		assert.Falsef(t, len(allowed) != 1 || allowed[0] != vocab.id("miner"), "after the tag, only the binary is legal, got %v", allowed)
	})

	// TODO: add comment
	t.Run("triggered constrainer re arms after a command", func(t *testing.T) {
		vocab := newWordVocab()
		dfa := compile(t, vocab, "miner list")

		c := NewTriggeredConstrainerFor([]tokenmask.Automaton{dfa}, 8, "<x>")
		c.Observe(0, "<x>")
		walkTo(c, vocab, 0, "miner list")

		assert.False(t, c.Active(), "a completed command path should release the row")
		require.True(t, c.Watching(), "a released row should re-arm for the next command")

		c.Observe(0, "<x>")
		assert.True(t, c.Active(), "a second command in the same generation must be constrained too")
		assert.Equalf(t, 2, c.Stats().Triggered, "Triggered = %d, want 2", c.Stats().Triggered)
	})
}

func TestConstrainer_Observe(t *testing.T) {
	// TODO: add comment
	t.Run("triggered constrainer buffers bounded text", func(t *testing.T) {
		dfa := compile(t, newWordVocab(), "miner list")
		c := NewTriggeredConstrainerFor([]tokenmask.Automaton{dfa}, 8, "<x>")

		for i := 0; i < 5000; i++ {
			c.Observe(0, "some prose that goes on and on ")
		}
		if got := len(c.seqs[0].seen); got > len("<x>") {
			assert.Failf(t, "unexpected", "the watcher kept %d bytes, want at most %d", got, len("<x>"))
		}
		assert.False(t, c.Active(), "prose must never trigger")
	})
}

// countingDriver fails the Nth Alloc call (1-based) when failOn is set.
type countingDriver struct {
	backend.GPUDriver
	failOn int
	allocs int
	frees  int
}

func (d *countingDriver) Alloc(n int64) (backend.DevicePtr, error) {
	d.allocs++
	if d.failOn != 0 && d.allocs == d.failOn {
		return nil, errors.New("alloc failed")
	}
	return d.GPUDriver.Alloc(n)
}

func (d *countingDriver) Free(p backend.DevicePtr) error {
	d.frees++
	return d.GPUDriver.Free(p)
}

func TestConstrainer_Watching(t *testing.T) {
	vocab := newWordVocab()
	dfa := compile(t, vocab, "cmd a")
	t.Run("nil is not watching", func(t *testing.T) {
		var c *Constrainer
		assert.False(t, c.Watching())
	})
	t.Run("an active row is watched", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		assert.True(t, c.Watching())
	})
	t.Run("a dormant row is watched", func(t *testing.T) {
		c := NewTriggeredConstrainerFor([]tokenmask.Automaton{dfa}, 4, "<x>")
		assert.True(t, c.Watching())
		assert.False(t, c.Active())
	})
	t.Run("a finished untriggered row is no longer watched", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		walkTo(c, vocab, 0, "cmd a")
		assert.False(t, c.Watching())
	})
	t.Run("rows without a grammar are never watched", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{nil, dfa}, 4)
		c.seqs[1].active = false
		assert.False(t, c.Watching())
	})
}

func TestConstrainer_Stats(t *testing.T) {
	vocab := newWordVocab()
	dfa := compile(t, vocab, "cmd a")
	t.Run("nil reports nothing", func(t *testing.T) {
		var c *Constrainer
		assert.Equal(t, ConstrainStats{}, c.Stats())
	})
	t.Run("a fresh constrainer reports nothing", func(t *testing.T) {
		assert.Equal(t, ConstrainStats{}, NewConstrainerFor([]tokenmask.Automaton{dfa}, 4).Stats())
	})
	t.Run("counts what happened", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa, dfa}, 4)
		c.Step()
		walkTo(c, vocab, 0, "cmd a")
		c.Advance(1, 777)
		st := c.Stats()
		assert.Equal(t, 1, st.Steps)
		assert.Equal(t, 2, st.Released)
		assert.Equal(t, 1, st.Rejected)
	})
	t.Run("returns a copy", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		st := c.Stats()
		st.Steps = 99
		assert.Zero(t, c.Stats().Steps)
	})
}

func TestConstrainer_Step(t *testing.T) {
	vocab := newWordVocab()
	dfa := compile(t, vocab, "cmd a")
	t.Run("nil is a no-op", func(t *testing.T) {
		var c *Constrainer
		assert.NotPanics(t, c.Step)
	})
	t.Run("counts steps while a row is constrained", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		c.Step()
		c.Step()
		assert.Equal(t, 2, c.Stats().Steps)
	})
	t.Run("does not count once every row is released", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		walkTo(c, vocab, 0, "cmd a")
		c.Step()
		assert.Zero(t, c.Stats().Steps)
	})
	t.Run("does not count while every row is dormant", func(t *testing.T) {
		c := NewTriggeredConstrainerFor([]tokenmask.Automaton{dfa}, 4, "<x>")
		c.Step()
		assert.Zero(t, c.Stats().Steps)
	})
}

func TestConstrainer_Gather(t *testing.T) {
	g, ctx := newCPUCtx(t)
	const vocabSize = 16
	logitsPtr := func(t *testing.T, rows int) backend.DevicePtr {
		t.Helper()
		vals := make([]float32, rows*vocabSize)
		for i := range vals {
			vals[i] = float32(i) * 0.5
		}
		p, err := g.Driver.Alloc(int64(len(vals) * 4))
		require.NoError(t, err)
		t.Cleanup(func() { g.Driver.Free(p) })
		require.NoError(t, g.Driver.MemcpyH2D(p, sliceAsBytes(vals)))
		return p
	}
	vocab := newWordVocab()
	dfa := compile(t, vocab, "cmd a", "cmd b", "cmd c")

	t.Run("reads the logits of the legal tokens of each constrained row", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa, nil, dfa}, 4)
		walkTo(c, vocab, 0, "cmd")
		walkTo(c, vocab, 2, "cmd")
		t.Cleanup(func() { c.Close(ctx) })
		allowed := dfa.Allowed(c.seqs[0].state)
		require.Len(t, allowed, 3)

		require.True(t, c.Gather(ctx, g.Engine, logitsPtr(t, 3), vocabSize))
		scores := make([]float32, 3*c.width)
		require.NoError(t, g.Driver.MemcpyD2H(sliceAsBytes(scores), c.dScores))
		for _, row := range []int{0, 2} {
			for i, tok := range allowed {
				assert.Equal(t, float32(row*vocabSize+int(tok))*0.5, scores[row*c.width+i], "row %d token %d", row, tok)
			}
		}
		assert.Equal(t, 1, c.Stats().GatheredSteps)
	})
	t.Run("the device sampler picks the best gathered legal token", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		walkTo(c, vocab, 0, "cmd")
		t.Cleanup(func() { c.Close(ctx) })
		allowed := dfa.Allowed(c.seqs[0].state)
		require.True(t, c.Gather(ctx, g.Engine, logitsPtr(t, 1), vocabSize))
		require.True(t, c.DeviceRow(0))
		best := allowed[0]
		for _, tok := range allowed {
			if tok > best {
				best = tok
			}
		}
		up := func(b []byte) backend.DevicePtr {
			p, err := g.Driver.Alloc(int64(max(len(b), 16)))
			require.NoError(t, err)
			require.NoError(t, g.Driver.MemcpyH2D(p, b))
			return p
		}
		meta := make([]int32, backend.SamplerMetaInts)
		meta[backend.SamplerMetaFlags] = backend.SamplerFlagGrammar
		scores, ids, width := c.DeviceBuffers()
		out := up(make([]byte, 64))
		require.NoError(t, g.Engine.(backend.RoundSampler).SampleRound(ctx, backend.SampleRoundArgs{
			Rows: 1, Tile: 1, K: 1, HistCap: 1, GramWidth: width, TopV: up(make([]byte, 16)), TopI: up(make([]byte, 16)),
			Meta: up(sliceAsBytes(meta)), Tree: up(make([]byte, 16)), Hist: up(make([]byte, 16)), GramScores: scores, GramIdx: ids, Out: out,
		}))
		res := make([]int32, backend.SamplerOutStride(1))
		require.NoError(t, g.Driver.MemcpyD2H(sliceAsBytes(res), out))
		assert.Equal(t, best, res[2], "logits grow with the token id, so the largest id wins")
	})
	t.Run("nothing to do for a nil constrainer, engine, driver or an inactive batch", func(t *testing.T) {
		var nilC *Constrainer
		assert.False(t, nilC.Gather(ctx, g.Engine, nil, vocabSize))
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		assert.False(t, c.Gather(ctx, nil, nil, vocabSize))
		assert.False(t, c.Gather(backend.DriverContext{}, g.Engine, nil, vocabSize))
		walkTo(c, vocab, 0, "cmd a")
		assert.False(t, c.Gather(ctx, g.Engine, nil, vocabSize), "no row is constrained any more")
	})
	t.Run("a row with no legal token or too many is skipped", func(t *testing.T) {
		wide := compile(t, vocab, "w a", "w b", "w c", "w d", "w e")
		c := NewConstrainerFor([]tokenmask.Automaton{wide}, 2)
		walkTo(c, vocab, 0, "w")
		require.Greater(t, len(wide.Allowed(c.seqs[0].state)), 2)
		assert.False(t, c.Gather(ctx, g.Engine, nil, vocabSize))
		assert.Equal(t, int32(-1), c.indices[0], "the slot stays unused")
	})
	t.Run("a failing allocation makes the gather give up", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		walkTo(c, vocab, 0, "cmd")
		bad := backend.DriverContext{Driver: failingDriver{GPUDriver: g.Driver, failAlloc: true}, Stream: ctx.Stream}
		assert.False(t, c.Gather(bad, g.Engine, logitsPtr(t, 1), vocabSize))
		assert.Zero(t, c.Stats().GatheredSteps)
	})
}

func TestConstrainer_ensureBuffers(t *testing.T) {
	g, ctx := newCPUCtx(t)
	dfa := compile(t, newWordVocab(), "cmd a")
	t.Run("allocates both buffers once", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver}
		cctx := backend.DriverContext{Driver: cd, Stream: ctx.Stream}
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		require.NoError(t, c.ensureBuffers(cctx))
		require.NoError(t, c.ensureBuffers(cctx))
		assert.Equal(t, 2, cd.allocs)
		assert.NotNil(t, c.dIndices)
		assert.NotNil(t, c.dScores)
		c.Close(cctx)
	})
	t.Run("a failure on the first allocation is reported", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver, failOn: 1}
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		assert.Error(t, c.ensureBuffers(backend.DriverContext{Driver: cd, Stream: ctx.Stream}))
		assert.Nil(t, c.dIndices)
	})
	t.Run("a failure on the second allocation frees the first", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver, failOn: 2}
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		assert.Error(t, c.ensureBuffers(backend.DriverContext{Driver: cd, Stream: ctx.Stream}))
		assert.Equal(t, 1, cd.frees)
		assert.Nil(t, c.dIndices)
		assert.Nil(t, c.dScores)
	})
}

func TestConstrainer_Close(t *testing.T) {
	g, ctx := newCPUCtx(t)
	dfa := compile(t, newWordVocab(), "cmd a")
	t.Run("frees the device buffers", func(t *testing.T) {
		cd := &countingDriver{GPUDriver: g.Driver}
		cctx := backend.DriverContext{Driver: cd, Stream: ctx.Stream}
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		require.NoError(t, c.ensureBuffers(cctx))
		c.Close(cctx)
		assert.Equal(t, 2, cd.frees)
		assert.Nil(t, c.dIndices)
		assert.Nil(t, c.dScores)
	})
	t.Run("is safe twice, without buffers, on nil and without a driver", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		assert.NotPanics(t, func() {
			c.Close(ctx)
			c.Close(ctx)
			c.Close(backend.DriverContext{})
			var nilC *Constrainer
			nilC.Close(ctx)
		})
	})
}

func TestConstrainer_Swap(t *testing.T) {
	vocab := newWordVocab()
	dfa := compile(t, vocab, "cmd a", "cmd b")
	t.Run("rows take their grammar state with them", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa, dfa}, 4)
		walkTo(c, vocab, 0, "cmd")
		before0, before1 := c.seqs[0].state, c.seqs[1].state
		require.NotEqual(t, before0, before1)
		c.Swap(0, 1)
		assert.Equal(t, before1, c.seqs[0].state)
		assert.Equal(t, before0, c.seqs[1].state)
	})
	t.Run("a row without a grammar swaps too", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa, nil}, 4)
		c.Swap(0, 1)
		assert.Nil(t, c.seqs[0].automaton)
		assert.NotNil(t, c.seqs[1].automaton)
	})
	t.Run("no-ops: nil, same row, out of range", func(t *testing.T) {
		var nilC *Constrainer
		c := NewConstrainerFor([]tokenmask.Automaton{dfa, dfa}, 4)
		walkTo(c, vocab, 0, "cmd")
		want := append([]seqGrammar(nil), c.seqs...)
		assert.NotPanics(t, func() {
			nilC.Swap(0, 1)
			c.Swap(1, 1)
			c.Swap(-1, 0)
			c.Swap(0, 2)
			c.Swap(5, 0)
		})
		assert.Equal(t, want[0].state, c.seqs[0].state)
		assert.Equal(t, want[1].state, c.seqs[1].state)
	})
}

func TestConstrainer_pickOpen(t *testing.T) {
	g, toks := newTestLine(t)
	idOf := func(s string) int32 {
		for i, tk := range toks {
			if tk == s {
				return int32(i)
			}
		}
		require.Failf(t, "no token", "%q", s)
		return -1
	}
	open := func(t *testing.T) (*Constrainer, *LineAutomaton) {
		t.Helper()
		a := g.newAutomaton()
		c := NewConstrainerFor([]tokenmask.Automaton{a}, 4)
		c.seqs[0].state = stepAll(t, a, toks, "go tool x query search \"a")
		require.True(t, a.Open(c.seqs[0].state))
		return c, a
	}
	t.Run("takes the best candidate the grammar accepts", func(t *testing.T) {
		c, _ := open(t)
		tok, ok := c.Pick(0, []int32{idOf("\n"), idOf("x"), idOf("y")}, []float32{3, 2, 1})
		require.True(t, ok)
		assert.Equal(t, idOf("x"), tok, "a newline cannot continue a quote, x can")
		assert.Equal(t, 1, c.Stats().OpenPicks)
		assert.True(t, c.seqs[0].active)
	})
	t.Run("a model with nothing acceptable is released", func(t *testing.T) {
		c, _ := open(t)
		tok, ok := c.Pick(0, []int32{idOf("\n")}, []float32{3})
		assert.False(t, ok)
		assert.Zero(t, tok)
		assert.Equal(t, 1, c.Stats().OpenMisses)
		assert.False(t, c.seqs[0].active)
		assert.Equal(t, 1, c.Stats().Released)
	})
	t.Run("a negative candidate ends the search", func(t *testing.T) {
		c, _ := open(t)
		_, ok := c.Pick(0, []int32{-1, idOf("x")}, []float32{3, 2})
		assert.False(t, ok)
		assert.Equal(t, 1, c.Stats().OpenMisses)
	})
	t.Run("no candidates at all", func(t *testing.T) {
		c, _ := open(t)
		_, ok := c.Pick(0, nil, nil)
		assert.False(t, ok)
		assert.Equal(t, 1, c.Stats().OpenMisses)
	})
	t.Run("a triggered row re-arms after a miss", func(t *testing.T) {
		a := g.newAutomaton()
		c := NewTriggeredConstrainerFor([]tokenmask.Automaton{a}, 4, "<x>")
		c.Observe(0, "<x>")
		c.seqs[0].state = stepAll(t, a, toks, "go tool x query search \"a")
		_, ok := c.Pick(0, nil, nil)
		assert.False(t, ok)
		assert.True(t, c.seqs[0].armed)
		assert.False(t, c.seqs[0].active)
	})
}

func TestConstrainer_release(t *testing.T) {
	vocab := newWordVocab()
	dfa := compile(t, vocab, "cmd a", "cmd b c")
	t.Run("a finished grammar with nothing left to write releases the row", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		walkTo(c, vocab, 0, "cmd a")
		assert.False(t, c.seqs[0].active)
		assert.Equal(t, 1, c.Stats().Released)
	})
	t.Run("a row in the middle of a phrase stays active", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		walkTo(c, vocab, 0, "cmd b")
		c.release(0)
		assert.True(t, c.seqs[0].active)
		assert.Zero(t, c.Stats().Released)
	})
	t.Run("a terminal state that still has continuations stays active", func(t *testing.T) {
		both := compile(t, vocab, "k", "k z")
		c := NewConstrainerFor([]tokenmask.Automaton{both}, 4)
		walkTo(c, vocab, 0, "k")
		require.True(t, both.Terminal(c.seqs[0].state))
		assert.True(t, c.seqs[0].active)
	})
	t.Run("an inactive row is left alone", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		c.seqs[0].active = false
		c.release(0)
		assert.Zero(t, c.Stats().Released)
	})
}

func TestConstrainer_releaseRow(t *testing.T) {
	dfa := compile(t, newWordVocab(), "cmd a")
	t.Run("deactivates and counts", func(t *testing.T) {
		c := NewConstrainerFor([]tokenmask.Automaton{dfa}, 4)
		c.releaseRow(&c.seqs[0])
		assert.False(t, c.seqs[0].active)
		assert.False(t, c.seqs[0].armed, "without a trigger the row stays free")
		assert.Equal(t, 1, c.Stats().Released)
	})
	t.Run("a triggered row re-arms and forgets what it saw", func(t *testing.T) {
		c := NewTriggeredConstrainerFor([]tokenmask.Automaton{dfa}, 4, "<x>")
		c.Observe(0, "<x>")
		c.seqs[0].seen = append(c.seqs[0].seen, "ab"...)
		c.releaseRow(&c.seqs[0])
		assert.True(t, c.seqs[0].armed)
		assert.Empty(t, c.seqs[0].seen)
	})
}

func TestModelRunner_vocabBytes(t *testing.T) {
	t.Run("a nil runner or one without a tokenizer has no vocabulary", func(t *testing.T) {
		var nilMR *ModelRunner
		_, err := nilMR.vocabBytes()
		assert.ErrorContains(t, err, "no tokenizer")
		_, err = (&ModelRunner{}).vocabBytes()
		assert.ErrorContains(t, err, "no tokenizer")
	})
	t.Run("builds the table once from the tokenizer", func(t *testing.T) {
		mr := newSyntheticGemma4Runner(t)
		table, err := mr.vocabBytes()
		require.NoError(t, err)
		require.NotNil(t, table)
		assert.Len(t, table.bytes, mr.Tokenizer.VocabSize())
		again, err := mr.vocabBytes()
		require.NoError(t, err)
		assert.Same(t, table, again)
	})
}

func TestModelRunner_NewCommandGrammar(t *testing.T) {
	mr := newSyntheticGemma4Runner(t)
	cmds := []Command{{Phrase: "hello", Slots: []Slot{{Kind: SLOT_INT, Required: true}}}}
	t.Run("no rows means no constrainer", func(t *testing.T) {
		c, err := mr.NewCommandGrammar(nil, 8, "")
		assert.NoError(t, err)
		assert.Nil(t, c)
	})
	t.Run("rows without commands mean no constrainer", func(t *testing.T) {
		c, err := mr.NewCommandGrammar([][]Command{nil, {}}, 8, "")
		assert.NoError(t, err)
		assert.Nil(t, c)
	})
	t.Run("a runner without a tokenizer is an error", func(t *testing.T) {
		c, err := (&ModelRunner{}).NewCommandGrammar([][]Command{cmds}, 8, "")
		assert.Error(t, err)
		assert.Nil(t, c)
	})
	t.Run("only rows with commands are constrained", func(t *testing.T) {
		c, err := mr.NewCommandGrammar([][]Command{cmds, nil}, 8, "")
		require.NoError(t, err)
		require.NotNil(t, c)
		require.Len(t, c.seqs, 2)
		assert.NotNil(t, c.seqs[0].automaton)
		assert.Nil(t, c.seqs[1].automaton)
		assert.True(t, c.seqs[0].active)
		assert.Equal(t, 8, c.width)
	})
	t.Run("a trigger holds the rows dormant", func(t *testing.T) {
		c, err := mr.NewCommandGrammar([][]Command{cmds}, 0, "<execute>")
		require.NoError(t, err)
		require.NotNil(t, c)
		assert.False(t, c.Active())
		assert.True(t, c.Watching())
		assert.Equal(t, DEFAULT_GRAMMAR_WIDTH, c.width, "a zero width takes the default")
	})
}
