package llm

import (
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/media/text/tokenmask"
)

const (
	// DEFAULT_GRAMMAR_WIDTH is how many legal tokens one row may gather per step.
	// A state with more is decided from the top candidates of the model instead.
	DEFAULT_GRAMMAR_WIDTH = 256 // TODO: add info
)

// Constrainer restricts what each sequence in a batch may emit, each to its
// own grammar.
//
// It exists to make tool calling deterministic. A model asked to invoke a
// command line tool has to spell that tool grammar exactly, and a small one
// frequently does not -- it invents a subcommand, drops a flag dashes, leaves
// out the argument the command needs, writes a word where a number goes. Each
// of those costs a generation, a refusal and a retry. Constraining the decoder
// removes the failure rather than detecting it: a token that cannot continue a
// legal command line is never sampled (see Command and LineAutomaton for what
// legal means).
//
// It is also cheaper than not constraining, which is the part that surprises.
// Where a grammar leaves a handful of legal tokens the ranking problem
// collapses: instead of reducing a 262144-entry row to its best 256, the
// decoder gathers the legal logits and takes the best of those -- measured at
// roughly a twelfth of the cost of the top-k it replaces, and exact where a
// top-k prefilter is not, since a legal token the model ranked below the cut
// is absent from a top-k result entirely.
//
// Grammars are PER SEQUENCE, not per batch. Two chats calling different tools
// with different capabilities have different legal sets, and a batch that
// could not mix them would force every constrained request to run alone --
// which is exactly the traffic this system produces most of. A row with no
// grammar decodes normally alongside rows that have one.
//
// A nil *Constrainer is valid and constrains nothing, so the decode loop can
// call through it unconditionally.
type Constrainer struct {
	seqs []seqGrammar

	// progs holds the compiled device programs (legal-token gather, wide-set first-match) by the buffers and shape they address.
	progs *backend.ProgramCache[conProgKey]

	// trigger, when set, holds every row dormant until its decoded text ends
	// with this string.
	//
	// It exists because a generation is not all one kind of thing. A model
	// writing prose, a plan or a question cannot be constrained to command
	// lines -- that would not make the prose correct, it would make it
	// impossible. But the moment it writes the opening tag of a command,
	// everything that follows IS a command, and from there an invented
	// subcommand can be made unrepresentable rather than merely refused.
	//
	// Empty means every row constrains from its first token, which is right
	// when the caller already knows a command is all that can come.
	trigger string

	// width bounds how many legal tokens one row may consider in a step. A
	// state with more falls back to the prefilter for that step rather than
	// truncating the legal set -- truncating would make a legal token
	// unreachable, a quieter failure than not helping.
	width int

	// indices is the packed [B x width] legal-token buffer uploaded each
	// step; scores is what the gather returns. Held here and reused so a
	// decode step allocates nothing.
	indices []int32
	// devRow[b]: row b next token is decided ON THE DEVICE by the sampler from the gathered
	// scores (backend.SamplerFlagGrammar); the host only advances the automaton.
	devRow []bool

	dIndices backend.DevicePtr
	dScores  backend.DevicePtr // gathered logits of the legal tokens (read by the sampler kernel)

	// wide[b]: row b is constrained, not open, and its legal set is wider than the gather. The device op FirstInSet decides it from the
	// top-k candidates against the row legal set (LaunchWide / AcceptWide); only its automaton advance runs on the host.
	wide             []bool
	setHost          []int32
	wideOut          []int32
	setRows          int
	setW             int
	dSet             backend.DevicePtr
	dWide            backend.DevicePtr
	dCapSet, dCapOut int64

	stats ConstrainStats
}

// seqGrammar is one batch row automaton and where it currently stands. A
// nil automaton means the row is unconstrained and decodes normally.
type seqGrammar struct {
	automaton tokenmask.Automaton
	state     tokenmask.State
	// active means this row next token is being constrained.
	active bool
	// armed means the row has a grammar but is waiting for its trigger. In
	// triggered mode a row cycles armed -> active -> armed, so a second
	// command later in the same generation is constrained too.
	armed bool
	// seen is the tail of this row decoded text, just long enough to
	// recognise the trigger. Bounded, so watching costs a fixed handful of
	// bytes per row however long the generation runs.
	seen []byte
}

// ConstrainStats records what constraining actually did, because the claims
// this type makes are measurable and should be measured.
type ConstrainStats struct {
	// Steps is how many decode steps ran with at least one constrained row.
	Steps int
	// GatheredSteps is how many of those took the exact path: the legal
	// logits read straight off the device.
	GatheredSteps int
	// GatheredRows is how many row-steps were decided from gathered logits.
	GatheredRows int
	// DegradedPicks counts the times a legal token had to be chosen without
	// the model opinion, because no gather covered that row and none of its
	// legal tokens survived the top-k prefilter. On the gather path this
	// should be zero; anywhere else it is the number that says what the
	// fallback costs.
	DegradedPicks int
	// OpenPicks is how many row-steps were in a state with too many legal
	// tokens to list (the inside of a quoted text) and took the best candidate
	// the grammar accepts.
	OpenPicks int
	// OpenMisses counts the open row-steps where no candidate was accepted, and
	// the row was released.
	OpenMisses int
	// Released is how many rows finished their grammar and returned to
	// ordinary decoding.
	Released int
	// Rejected is how many rows were released because a token arrived that
	// their grammar did not allow -- which means something emitted a token
	// Pick did not choose. Non-zero is a bug worth finding.
	Rejected int
	// Triggered is how many times a dormant row saw its trigger and began
	// constraining. In triggered mode this is the count that says the
	// feature is doing anything at all: zero means every command was written
	// unconstrained, whatever the other numbers say.
	Triggered int
}

// TODO: add comment
func NewConstrainerFor(grammars []tokenmask.Automaton, width int) *Constrainer {
	if len(grammars) == 0 {
		return nil
	}
	if width < 1 {
		width = DEFAULT_GRAMMAR_WIDTH
	}

	seqs := make([]seqGrammar, len(grammars))
	any := false
	for i, automaton := range grammars {
		if automaton == nil {
			continue
		}
		seqs[i] = seqGrammar{automaton: automaton, state: tokenmask.START, active: true}
		any = true
	}
	if !any {
		return nil
	}

	return &Constrainer{
		seqs:    seqs,
		width:   width,
		indices: make([]int32, len(grammars)*width),
		devRow:  make([]bool, len(grammars)),
		wide:    make([]bool, len(grammars)),
	}
}

// TODO: add comment
func NewTriggeredConstrainerFor(grammars []tokenmask.Automaton, width int, trigger string) *Constrainer {
	c := NewConstrainerFor(grammars, width)
	if c == nil || trigger == "" {
		return c
	}
	c.trigger = trigger
	for i := range c.seqs {
		if c.seqs[i].automaton == nil {
			continue
		}
		c.seqs[i].active = false
		c.seqs[i].armed = true
		c.seqs[i].seen = make([]byte, 0, len(trigger))
	}
	return c
}

// TODO: add comment
func (c *Constrainer) Active() bool {
	if c == nil {
		return false
	}
	for i := range c.seqs {
		if c.seqs[i].active {
			return true
		}
	}
	return false
}

// TODO: add comment
func (c *Constrainer) Watching() bool {
	if c == nil {
		return false
	}
	for i := range c.seqs {
		if c.seqs[i].active || c.seqs[i].armed {
			return true
		}
	}
	return false
}

// TODO: add comment
func (c *Constrainer) Observe(b int, text string) {
	if c == nil || b >= len(c.seqs) || text == "" {
		return
	}
	seq := &c.seqs[b]

	if c.trigger == "" || !seq.armed || seq.active {
		return
	}

	seq.seen = append(seq.seen, text...)
	if extra := len(seq.seen) - len(c.trigger); extra > 0 {
		seq.seen = append(seq.seen[:0], seq.seen[extra:]...)
	}
	if string(seq.seen) != c.trigger {
		return
	}

	seq.active = true
	seq.armed = false
	seq.state = tokenmask.START
	seq.seen = seq.seen[:0]
	c.stats.Triggered++
}

// TODO: add comment
func (c *Constrainer) Stats() ConstrainStats {
	if c == nil {
		return ConstrainStats{}
	}
	return c.stats
}

// TODO: add comment
func (c *Constrainer) Step() {
	if c != nil && c.Active() {
		c.stats.Steps++
	}
}

// TODO: add comment
func (c *Constrainer) Gather(ctx backend.DriverContext, eng backend.MathEngine, logits backend.DevicePtr, vocabSize int) bool {
	if c == nil || eng == nil || ctx.Driver == nil || !c.Active() {
		return false
	}

	any := false
	for b := range c.seqs {
		c.devRow[b] = false
		c.wide[b] = false
		base := b * c.width
		for i := 0; i < c.width; i++ {
			c.indices[base+i] = -1
		}
		if !c.seqs[b].active {
			continue
		}
		allowed := c.seqs[b].automaton.Allowed(c.seqs[b].state)
		if len(allowed) > c.width {
			if open, ok := c.seqs[b].automaton.(OpenAutomaton); !ok || !open.Open(c.seqs[b].state) {
				c.wide[b] = true
			}
		}
		if len(allowed) == 0 || len(allowed) > c.width {
			continue
		}
		copy(c.indices[base:base+len(allowed)], allowed)
		any = true
		if open, ok := c.seqs[b].automaton.(OpenAutomaton); !ok || !open.Open(c.seqs[b].state) {
			c.devRow[b] = true
		}
	}
	if !any {
		return false
	}

	if err := c.ensureBuffers(ctx); err != nil {
		return false
	}
	if err := ctx.Driver.MemcpyH2D(c.dIndices, sliceAsBytes(c.indices)); err != nil {
		return false
	}
	if err := c.launch(ctx, eng, conProgKey{kind: conGather, a: backend.KeyOf(logits), b: backend.KeyOf(c.dIndices), c: backend.KeyOf(c.dScores), n1: c.width, n2: vocabSize, n3: len(c.seqs)}, func(r *backend.Rec) {
		r.Call("GatherLogits", r.Ext(logits), r.Ext(c.dIndices), r.Ext(c.dScores), c.width, vocabSize, len(c.seqs))
	}); err != nil {
		return false
	}

	c.stats.GatheredSteps++
	return true
}

// DeviceBuffers returns the gathered legal-token scores and ids (both [rows x width]) the
// device sampler reads for the rows DeviceRow reports, and the row width.
func (c *Constrainer) DeviceBuffers() (scores, ids backend.DevicePtr, width int) {
	if c == nil {
		return nil, nil, 0
	}
	return c.dScores, c.dIndices, c.width
}

// DeviceRow reports whether the last Gather left row b's choice to the device sampler
// (the row is constrained, its legal set fits the width and is not an open automaton).
func (c *Constrainer) DeviceRow(b int) bool {
	return c != nil && b >= 0 && b < len(c.devRow) && c.devRow[b] && c.seqs[b].active
}

// NeedsCandidates reports whether some constrained row must still be decided on the host from the top-k candidates: the rows whose
// state is an open automaton (membership of a candidate in the grammar is automaton logic, Accepts) or whose legal set is empty
// (the row is released). Rows with a gathered legal set are decided by the device sampler, rows with a legal set wider than the
// gather by the FirstInSet device op (LaunchWide); neither needs the candidates on the host.
func (c *Constrainer) NeedsCandidates() bool {
	if c == nil {
		return false
	}
	for b := range c.seqs {
		if c.seqs[b].active && !c.DeviceRow(b) && !c.WideRow(b) {
			return true
		}
	}
	return false
}

// WideRow reports whether the last Gather left row b to the FirstInSet op: constrained, not open, legal set wider than the gather.
func (c *Constrainer) WideRow(b int) bool {
	return c != nil && b >= 0 && b < len(c.wide) && c.wide[b] && c.seqs[b].active
}

// LaunchWide enqueues, behind the top-k of the same round, the FirstInSet op for every wide row: the first of its k candidates
// (topI, [rows x k], best first) that is a member of the row's legal set. Call it after Gather and the top-k, before the stream is
// synchronized, then ReadWide. Does nothing when no row is wide.
func (c *Constrainer) LaunchWide(ctx backend.DriverContext, eng backend.MathEngine, topI backend.DevicePtr, k int) error {
	if c == nil || eng == nil || ctx.Driver == nil {
		return nil
	}
	rows, w := 0, 0
	for b := range c.seqs {
		if c.WideRow(b) {
			rows = b + 1
			w = max(w, len(c.seqs[b].automaton.Allowed(c.seqs[b].state)))
		}
	}
	if rows == 0 {
		c.setRows = 0
		return nil
	}
	need := int64(rows * w * 4)
	if c.dSet == nil || need > c.dCapSet {
		if c.dSet != nil {
			_ = ctx.Driver.Free(c.dSet)
			c.dSet = nil
		}
		p, err := ctx.Driver.Alloc(need)
		if err != nil {
			return fmt.Errorf("grammar: alloc legal sets: %w", err)
		}
		c.dSet, c.dCapSet = p, need
	}
	if c.dWide == nil || int64(rows*4) > c.dCapOut {
		if c.dWide != nil {
			_ = ctx.Driver.Free(c.dWide)
			c.dWide = nil
		}
		p, err := ctx.Driver.Alloc(int64(len(c.seqs)*4 + 64))
		if err != nil {
			return fmt.Errorf("grammar: alloc wide result: %w", err)
		}
		c.dWide, c.dCapOut = p, int64(len(c.seqs)*4+64)
	}
	if cap(c.setHost) < rows*w {
		c.setHost = make([]int32, rows*w)
	}
	set := c.setHost[:rows*w]
	for b := 0; b < rows; b++ {
		row := set[b*w : (b+1)*w]
		for i := range row {
			row[i] = math.MaxInt32
		}
		if c.WideRow(b) {
			copy(row, c.seqs[b].automaton.Allowed(c.seqs[b].state))
		}
	}
	if err := ctx.Driver.MemcpyH2D(c.dSet, sliceAsBytes(set)); err != nil {
		return err
	}
	if err := c.launch(ctx, eng, conProgKey{kind: conWide, a: backend.KeyOf(topI), b: backend.KeyOf(c.dSet), c: backend.KeyOf(c.dWide), n1: rows, n2: k, n3: w}, func(r *backend.Rec) {
		r.Call("FirstInSet", r.Ext(topI), r.Ext(c.dSet), r.Ext(c.dWide), rows, k, w)
	}); err != nil {
		return err
	}
	c.setRows, c.setW = rows, w
	return nil
}

// ReadWide copies the FirstInSet result back (call after the stream is synchronized).
func (c *Constrainer) ReadWide(driver backend.GPUDriver) error {
	if c == nil || c.setRows == 0 {
		return nil
	}
	if cap(c.wideOut) < c.setRows {
		c.wideOut = make([]int32, len(c.seqs))
	}
	c.wideOut = c.wideOut[:c.setRows]
	return driver.MemcpyD2H(sliceAsBytes(c.wideOut), c.dWide)
}

// AcceptWide takes the token FirstInSet chose for the wide row b (the best candidate the grammar allows, else the first legal token,
// counted as a degraded pick) and advances the row's automaton. It returns that token.
func (c *Constrainer) AcceptWide(b int) (int32, bool) {
	if !c.WideRow(b) || b >= len(c.wideOut) {
		return 0, false
	}
	token := c.wideOut[b]
	if token < 0 {
		c.stats.DegradedPicks++
		token = c.seqs[b].automaton.Allowed(c.seqs[b].state)[0]
	}
	c.Advance(b, token)
	return token, true
}

// Accept records the token the device sampler picked for DeviceRow b and advances the
// row's automaton.
func (c *Constrainer) Accept(b int, token int32) {
	if c == nil || b >= len(c.seqs) || !c.seqs[b].active {
		return
	}
	c.stats.GatheredRows++
	c.Advance(b, token)
}

// TODO: add comment
func (c *Constrainer) ensureBuffers(ctx backend.DriverContext) error {
	if c.dIndices != nil {
		return nil
	}
	bytes := int64(len(c.indices)) * 4

	indices, err := ctx.Driver.Alloc(bytes)
	if err != nil {
		return err
	}
	scores, err := ctx.Driver.Alloc(bytes)
	if err != nil {
		_ = ctx.Driver.Free(indices)
		return err
	}
	c.dIndices, c.dScores = indices, scores
	return nil
}

// Pick decides row b from the model's top candidates (candIdx descending): the best candidate the grammar allows.
// It is the host decision for rows the device sampler does not take (DeviceRow false): an open
// automaton, or a legal set wider than the gather. No logits math happens here, only a membership test.
func (c *Constrainer) Pick(b int, candIdx []int32, candVals []float32) (int32, bool) {
	if c == nil || b >= len(c.seqs) || !c.seqs[b].active {
		return 0, false
	}
	seq := &c.seqs[b]

	if open, ok := seq.automaton.(OpenAutomaton); ok && open.Open(seq.state) {
		return c.pickOpen(b, seq, open, candIdx)
	}

	allowed := seq.automaton.Allowed(seq.state)
	if len(allowed) == 0 {
		c.release(b)
		return 0, false
	}

	// Rows whose legal set was gathered are decided on the device (Accept); this is the
	// candidate path for the rest.
	picked, informed := tokenmask.PickFromCandidates(allowed, candIdx, candVals)
	if !informed {
		c.stats.DegradedPicks++
	}
	token := picked

	c.Advance(b, token)
	return token, true
}

// pickOpen decides a row whose state allows too much to list: the best
// candidate of the model that the grammar accepts. A model that has nothing
// acceptable among its candidates is released, since choosing for it would be
// choosing at random.
func (c *Constrainer) pickOpen(b int, seq *seqGrammar, open OpenAutomaton, candIdx []int32) (int32, bool) {
	for _, token := range candIdx {
		if token < 0 {
			break
		}
		if open.Accepts(seq.state, token) {
			c.stats.OpenPicks++
			c.Advance(b, token)
			return token, true
		}
	}
	c.stats.OpenMisses++
	c.releaseRow(seq)
	return 0, false
}

// TODO: add comment
func (c *Constrainer) Advance(b int, token int32) {
	if c == nil || b >= len(c.seqs) || !c.seqs[b].active {
		return
	}
	seq := &c.seqs[b]
	next, ok := seq.automaton.Step(seq.state, token)
	if !ok {
		seq.active = false
		c.stats.Released++
		c.stats.Rejected++
		if c.trigger != "" {
			seq.armed = true
			seq.seen = seq.seen[:0]
		}
		return
	}
	seq.state = next
	c.release(b)
}

// release returns a row to ordinary decoding once its grammar is finished.
func (c *Constrainer) release(b int) {
	if !c.seqs[b].active {
		return
	}
	seq := &c.seqs[b]
	if !(seq.automaton.Terminal(seq.state) && len(seq.automaton.Allowed(seq.state)) == 0) {
		return
	}
	c.releaseRow(seq)
}

func (c *Constrainer) releaseRow(seq *seqGrammar) {
	seq.active = false
	c.stats.Released++
	if c.trigger != "" {
		seq.armed = true
		seq.seen = seq.seen[:0]
	}
}

// TODO: add comment
func (c *Constrainer) Close(ctx backend.DriverContext) {
	if c != nil && c.progs != nil {
		if ctx.Driver != nil {
			_ = ctx.Driver.SynchronizeDevice()
		}
		c.progs.Release()
	}
	if c != nil && ctx.Driver != nil {
		if c.dSet != nil {
			_ = ctx.Driver.Free(c.dSet)
			c.dSet = nil
		}
		if c.dWide != nil {
			_ = ctx.Driver.Free(c.dWide)
			c.dWide = nil
		}
	}
	if c == nil || c.dIndices == nil || ctx.Driver == nil {
		return
	}
	_ = ctx.Driver.Free(c.dIndices)
	_ = ctx.Driver.Free(c.dScores)
	c.dIndices, c.dScores = nil, nil
}

// Swap exchanges the grammar state of rows a and b: a row the decoder moves to
// another slot (see GenerateBatched, which packs the rows still decoding into the
// first slots) takes its grammar with it.
func (c *Constrainer) Swap(a, b int) {
	if c == nil || a == b || a < 0 || b < 0 || a >= len(c.seqs) || b >= len(c.seqs) {
		return
	}
	c.seqs[a], c.seqs[b] = c.seqs[b], c.seqs[a]
}

// vocabularyCache holds the vocabulary of the loaded model as bytes, built once.
type vocabularyCache struct {
	once  sync.Once
	table *vocabTable
}

// vocabBytes is what each token of the loaded model writes.
func (mr *ModelRunner) vocabBytes() (*vocabTable, error) {
	if mr == nil || mr.Tokenizer == nil {
		return nil, fmt.Errorf("grammar: no tokenizer loaded")
	}
	mr.vocab.once.Do(func() {
		tok := mr.Tokenizer
		mr.vocab.table = newVocabTable(tok.VocabSize(), func(id int32) []byte {
			text, err := tok.Decode([]int32{id})
			if err != nil {
				return nil
			}
			return []byte(text)
		})
	})
	return mr.vocab.table, nil
}

// NewCommandGrammar builds the constrainer of a batch: row i may write the
// commands of rows[i], and none when that is empty. trigger holds each row
// dormant until its text ends with it, see Constrainer.
func (mr *ModelRunner) NewCommandGrammar(rows [][]Command, width int, trigger string) (*Constrainer, error) {
	if len(rows) == 0 {
		return nil, nil
	}
	table, err := mr.vocabBytes()
	if err != nil {
		return nil, err
	}

	automata := make([]tokenmask.Automaton, len(rows))
	any := false
	for i, cmds := range rows {
		if len(cmds) == 0 {
			continue
		}
		automata[i] = newLineGrammar(cmds, table).newAutomaton()
		any = true
	}
	if !any {
		return nil, nil
	}
	return NewTriggeredConstrainerFor(automata, width, trigger), nil
}

// conProgKey names a grammar device program by what it addresses and its shape.
type conProgKey struct {
	kind       uint8
	a, b, c    backend.PtrKey
	n1, n2, n3 int
}

const (
	conGather uint8 = iota + 1 // legal-token logits gather
	conWide                    // first candidate inside a wide legal set
)

// launch replays the program of key, recording and compiling it with record on first use. Buffers are re-allocated only by
// growing, which changes their addresses and therefore the key.
func (c *Constrainer) launch(ctx backend.DriverContext, eng backend.MathEngine, key conProgKey, record func(*backend.Rec)) error {
	if c.progs == nil {
		c.progs = backend.NewProgramCache[conProgKey](nil)
	}
	p, err := c.progs.GetOr(key, func() (*backend.Program, error) {
		r := backend.NewRec(eng, ctx)
		record(r)
		return r.Build(nil)
	})
	if err != nil {
		return err
	}
	return p.Launch()
}
