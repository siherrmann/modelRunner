package store

import (
	"encoding/json"
	"fmt"
	"sync"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// memory_stream.go (store/2): the endless conversation stream of a person. One user has exactly ONE stream. Its state lives in the person's memory
// directory as STREAM EVENTS carried by the content WAL (cs_wal_ext.go) and sealed into stream.run:
//
//	evTokens    tokens appended to the log at an offset         (Persist)
//	evTurn      one exchange (JSON)                              (AppendTurn)
//	evState     the first turn of the hot window                 (Persist)
//	evTruncate  rollback: the log cut to n tokens, k turns kept  (TruncateStream)
//
// Load replays the events in order. The block refs of the sealed 128-token blocks are not stored separately: they are the live stream blocks of the
// store in stream order (Scope.streamRefs). The files stream.tok, refs.bin, turns.jsonl and state.json of format 1 do not exist any more.

// Turn is one exchange of the user's conversation.
type Turn struct {
	U   string `json:"u"`
	A   string `json:"a"`
	Off int    `json:"o"` // offset of the turn's neutral rendering in the stream log
	N   int    `json:"n"` // tokens of the turn rendered with the chat template (budget accounting)
}

// Stream is the loaded stream of one user.
type Stream struct {
	Log      []int32
	Turns    []Turn
	HotStart int

	sc     *Scope
	mu     sync.Mutex
	refs   []models.Ref       // stream block ordinal -> ref
	refOrd map[models.Ref]int // ref -> block ordinal
	saved  int                // tokens of Log already committed
	facts  *TurnFacts         // the time axis and measures of the turns (turnfacts.go)
}

// Scope is the store the stream was loaded from (nil before the first Load).
func (s *Stream) Scope() *Scope { return s.sc }

// streamEvents returns the stream events visible in the view, oldest first.
func (v *csView) streamEvents() ([]streamEv, error) {
	var out []streamEv
	for _, rs := range v.g.runs {
		if err := rs.each(fStream, func(k, val []byte) error {
			if models.Epoch(unkey64(k)) > v.epoch {
				return nil
			}
			var ev streamEv
			d := newDec(val)
			ev.get(d)
			if d.err != nil {
				return d.err
			}
			out = append(out, ev)
			return nil
		}); err != nil {
			return nil, err
		}
	}
	v.cs.mu.RLock()
	for _, ev := range v.g.tx.stream {
		if ev.epoch > v.epoch {
			break
		}
		out = append(out, ev)
	}
	v.cs.mu.RUnlock()
	return out, nil
}

// replayStream folds the events into log, turns and hot window start.
func replayStream(evs []streamEv) (log []int32, turns []Turn, hot int, err error) {
	for _, ev := range evs {
		switch ev.kind {
		case evTokens:
			if int(ev.a) != len(log) {
				return nil, nil, 0, fmt.Errorf("store: stream event at offset %d but the log has %d tokens", ev.a, len(log))
			}
			log = append(log, ev.toks...)
		case evTurn:
			var t Turn
			if json.Unmarshal([]byte(ev.s), &t) == nil {
				turns = append(turns, t)
			}
		case evState:
			hot = int(ev.a)
		case evTruncate:
			if int(ev.a) < len(log) {
				log = log[:ev.a]
			}
			if int(ev.b) < len(turns) {
				turns = turns[:ev.b]
			}
			hot = int(ev.c)
		}
	}
	if hot > len(turns) || hot < 0 {
		hot = 0
	}
	return log, turns, hot, nil
}

// streamRefs lists the live blocks of the stream in stream order.
func (sc *Scope) streamRefs() []models.Ref {
	v, err := sc.cs.acquire()
	if err != nil {
		return nil
	}
	defer v.release()
	type pr struct {
		pos uint64
		id  models.BlockID
	}
	var l []pr
	sid := sourceID(streamSource)
	for _, id := range v.sourceBlocks(streamSource, -1) {
		if bi, ok := v.lookup(id); ok && bi.src == sid {
			l = append(l, pr{bi.pos0, id})
		}
	}
	sortSlice(l, func(a, b pr) bool { return a.pos < b.pos || a.pos == b.pos && a.id < b.id })
	out := make([]models.Ref, len(l))
	for i, x := range l {
		out[i] = sc.cs.ref(x.id)
	}
	return out
}

// Load reads the stream of the person's scope and replaces the loaded state.
func (s *Stream) Load(sc *Scope) error {
	v, err := sc.cs.acquire()
	if err != nil {
		return err
	}
	evs, err := v.streamEvents()
	v.release()
	if err != nil {
		return err
	}
	log, turns, hot, err := replayStream(evs)
	if err != nil {
		return err
	}
	refs := sc.streamRefs()
	s.mu.Lock()
	s.sc, s.refs, s.saved = sc, refs, len(log)
	s.refOrd = make(map[models.Ref]int, len(refs))
	for o, r := range refs {
		s.refOrd[r] = o
	}
	s.mu.Unlock()
	s.Log, s.Turns, s.HotStart = log, turns, hot
	return nil
}

// Reset empties the token log, the turns and the hot window start. The block refs and the scope stay (they are replaced by the next Load).
func (s *Stream) Reset() { s.Log, s.Turns, s.HotStart = nil, nil, 0 }

// commitStream commits stream events as batches (at most WALMaxBatchTokens tokens each).
func (sc *Scope) commitStream(evs []streamEv) error {
	var cur []streamEv
	n := 0
	flush := func() error {
		if len(cur) == 0 {
			return nil
		}
		cb, err := sc.cs.begin(streamSource, 0)
		if err != nil {
			return err
		}
		cb.stream = cur
		_, err = cb.commit()
		cur, n = nil, 0
		return err
	}
	for _, ev := range evs {
		for len(ev.toks) > models.WALMaxBatchTokens { // split a big import into batches
			head := ev
			head.toks = ev.toks[:models.WALMaxBatchTokens]
			if err := flush(); err != nil {
				return err
			}
			cur, n = append(cur, head), len(head.toks)
			if err := flush(); err != nil {
				return err
			}
			ev.a += int64(models.WALMaxBatchTokens)
			ev.toks = ev.toks[models.WALMaxBatchTokens:]
		}
		if n+len(ev.toks) > models.WALMaxBatchTokens {
			if err := flush(); err != nil {
				return err
			}
		}
		cur, n = append(cur, ev), n+len(ev.toks)
	}
	return flush()
}

// Persist commits the tokens of the log that are not in the store yet and the hot window start.
func (s *Stream) Persist() error {
	var evs []streamEv
	if len(s.Log) > s.saved {
		evs = append(evs, streamEv{kind: evTokens, a: int64(s.saved), toks: append([]int32(nil), s.Log[s.saved:]...)})
	}
	evs = append(evs, streamEv{kind: evState, a: int64(s.HotStart)})
	if err := s.sc.commitStream(evs); err != nil {
		return err
	}
	s.saved = len(s.Log)
	return nil
}

// AppendTurn commits the record of an exchange and keeps it in Turns.
func (s *Stream) AppendTurn(rec Turn) error {
	b, _ := json.Marshal(rec)
	if err := s.sc.commitStream([]streamEv{{kind: evTurn, s: string(b)}}); err != nil {
		return err
	}
	s.Turns = append(s.Turns, rec)
	return nil
}

// Blocks is the number of sealed blocks of the stream.
func (s *Stream) Blocks() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.refs)
}

// RefList returns a copy of the block refs in block order.
func (s *Stream) RefList() []models.Ref {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]models.Ref(nil), s.refs...)
}

// Ord returns the block ordinal of a ref of the user's stream.
func (s *Stream) Ord(ref models.Ref) (int, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	o, ok := s.refOrd[ref]
	return o, ok
}

// AddRef registers the sealed block with the given ordinal (it must be the next one). registered is false (and nothing changed) when the ordinal is
// not the next one. The ref itself is already durable: it is the block the store committed.
func (s *Stream) AddRef(ordinal int, ref models.Ref) (registered bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if ordinal != len(s.refs) {
		return false, fmt.Errorf("endless memory: block %d arrives after %d stored", ordinal, len(s.refs))
	}
	s.refs = append(s.refs, ref)
	if s.refOrd == nil {
		s.refOrd = map[models.Ref]int{}
	}
	s.refOrd[ref] = ordinal
	return true, nil
}

// HotOffset is the log offset where the hot turns start (blocks overlapping the hot region are visible in the prompt already).
func (s *Stream) HotOffset() int {
	if s.HotStart < len(s.Turns) {
		return s.Turns[s.HotStart].Off
	}
	return len(s.Log)
}

// TruncateStream cuts a personal stream back to the rollback plan: the log ends where the last kept mark says (CutPos) -- or, for a plan whose cut falls
// before the first mark, at the last kept block. removed is the set of removed refs of the plan. It returns the number of kept blocks; ok is false when
// the principal has no stream state (a user who never chatted), in which case nothing was done. The cut is ONE stream event (evTruncate); the blocks
// of the stream were removed by the content stage of the rollback before.
func (m *Manager) TruncateStream(p *models.RollbackPlan, removed map[models.Ref]bool) (nKept int, ok bool, err error) {
	sc, err := m.principalScope(p.PID, false)
	if err != nil {
		return 0, false, nil
	}
	v, err := sc.cs.acquire()
	if err != nil {
		return 0, false, err
	}
	evs, err := v.streamEvents()
	v.release()
	if err != nil {
		return 0, false, err
	}
	if len(evs) == 0 {
		return 0, false, nil // no stream state
	}
	log, turns, hot, err := replayStream(evs)
	if err != nil {
		return 0, false, err
	}
	cur := len(log)
	nKept = len(sc.streamRefs())
	newLen := intconv.To[int](p.CutPos)
	if !p.HasCut || p.CutPos == 0 || newLen > cur {
		newLen = nKept * models.StreamBlockTokens
	}
	if newLen > cur {
		newLen = cur
	}
	// keep the turns that end at or before newLen; the log ends at the end of the last kept turn
	keepTurns, end := 0, 0
	for i := range turns {
		next := cur
		if i+1 < len(turns) {
			next = turns[i+1].Off
		}
		if next <= newLen {
			keepTurns, end = i+1, next
		} else {
			break
		}
	}
	if len(turns) > 0 {
		newLen = end
	}
	// blocks beyond the new log end (legacy data without marks) are removed as well
	if nKept*models.StreamBlockTokens > newLen {
		var extra []models.Ref
		for i, r := range sc.streamRefs() {
			if i >= newLen/models.StreamBlockTokens {
				extra = append(extra, r)
			}
		}
		if len(extra) > 0 {
			if _, err := sc.ForgetRefs(extra); err != nil {
				return nKept, true, err
			}
			for _, r := range extra {
				removed[r] = true
			}
			nKept = len(sc.streamRefs())
		}
	}
	hotMoved := hot > keepTurns
	if hotMoved {
		hot = keepTurns
	}
	if newLen < cur || keepTurns < len(turns) || hotMoved {
		if err := sc.commitStream([]streamEv{{kind: evTruncate, a: int64(newLen), b: int64(keepTurns), c: int64(hot)}}); err != nil {
			return nKept, true, err
		}
	}
	return nKept, true, nil
}
