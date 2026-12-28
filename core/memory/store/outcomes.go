package store

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/storage/seglog"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// outcomes.go (W6, P5b): the outcome log of a principal -- the append-only record of what the system did for the user and how it turned out (models.Outcome):
// which blocks a turn showed and which of them the answer used, which tool call answered which task and how the result verified (ok / empty / error /
// missing path / test red), and the user's /good and /bad. It is the ONLY input of learning from use: the worker reads it from a watermark, applies the
// co-retrieval of grounded answers to the affinity weights and the use channel (learn.go), and builds training examples from the verified tool traces. The
// log never influences an answer.
//
// Storage: a gpuer/storage/seglog directory next to the data it describes (<state dir>/outcomes of a person or group, <root>/global-outcomes of the global
// scope), one record per Append (kind byte + JSON), checksummed, a torn tail is dropped on read. Records are never edited. Provenance: every record carries
// the commit epoch of the principal's store, the writer (member id) and the time; rollback (Revert) rewrites the log without the records after the cut,
// without those of a removed contributor and without those whose evidence blocks were removed, and starts a new generation (GEN) so that a consumer's
// watermark is recognised as stale.

// OutcomeMark is a position in the log: the generation of the log and the seglog position right behind the last record handled. The zero mark is the
// beginning.
type OutcomeMark struct {
	Gen uint64 `json:"gen"`
	Seg uint32 `json:"seg"`
	Off uint64 `json:"off"`
}

// OutcomeLog is the outcome log of one principal.
type OutcomeLog struct {
	pm  *Memory
	dir string
}

// OutcomeLog returns the outcome log of the principal (global scope: <root>/global-outcomes).
func (pm *Memory) OutcomeLog() *OutcomeLog {
	if pm.Dir == "" { // a RAM-only memory has no files
		return &OutcomeLog{pm: pm}
	}
	return &OutcomeLog{pm: pm, dir: pm.File("outcomes")}
}

var (
	outcomeLocks sync.Map // dir -> *sync.Mutex: one writer per log inside this process
	outcomeSeq   atomic.Uint64
)

func (o *OutcomeLog) lock() func() {
	v, _ := outcomeLocks.LoadOrStore(strings.ToLower(filepath.Clean(o.dir)), &sync.Mutex{})
	mu := v.(*sync.Mutex)
	mu.Lock()
	return mu.Unlock
}

func nextSeq() uint64 {
	for {
		now, last := uint64(time.Now().UnixNano()), outcomeSeq.Load()
		if now <= last {
			now = last + 1
		}
		if outcomeSeq.CompareAndSwap(last, now) {
			return now
		}
	}
}

const (
	outcomeSegBytes = 4 << 20
	genFile         = "GEN"
)

// recover completes an interrupted rewrite (Revert): a missing log with a leftover ".old" is the old log, a leftover ".new" is dropped.
func (o *OutcomeLog) recover() {
	if o.dir == "" {
		return
	}
	_ = os.RemoveAll(o.dir + ".new")
	if _, err := os.Stat(o.dir); err != nil {
		if _, oerr := os.Stat(o.dir + ".old"); oerr == nil {
			_ = os.Rename(o.dir+".old", o.dir)
		}
		return
	}
	_ = os.RemoveAll(o.dir + ".old")
}

func (o *OutcomeLog) gen() uint64 {
	b, err := os.ReadFile(filepath.Join(o.dir, genFile))
	if err != nil {
		return 0
	}
	g, _ := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
	return g
}

var openLogs = struct {
	sync.Mutex
	m map[string]*seglog.Log
}{m: map[string]*seglog.Log{}}

func logKey(dir string) string { return strings.ToLower(filepath.Clean(dir)) }

// open returns the process-wide handle of the log (nil, nil when it does not exist and create is false). The handle stays open: an append goes into the
// segment that is already active instead of starting a segment per record. Close/CloseOutcomeLogs release it (Manager.Close does).
func (o *OutcomeLog) open(create bool) (*seglog.Log, error) {
	if o.dir == "" {
		if create {
			return nil, errNoOutcomeDir
		}
		return nil, nil
	}
	openLogs.Lock()
	defer openLogs.Unlock()
	if l, ok := openLogs.m[logKey(o.dir)]; ok {
		return l, nil
	}
	o.recover()
	if !create {
		if _, err := os.Stat(o.dir); err != nil {
			return nil, nil
		}
	}
	l, err := seglog.Open(o.dir, seglog.Options{Align: 1, SegmentBytes: outcomeSegBytes})
	if err == nil {
		openLogs.m[logKey(o.dir)] = l
	}
	return l, err
}

// Close releases the open handle of the log (the next use reopens it).
func (o *OutcomeLog) Close() error {
	if o.dir == "" {
		return nil
	}
	openLogs.Lock()
	defer openLogs.Unlock()
	l, ok := openLogs.m[logKey(o.dir)]
	if !ok {
		return nil
	}
	delete(openLogs.m, logKey(o.dir))
	return l.Close()
}

// CloseOutcomeLogs releases the handles of all outcome logs below root (a Manager closes the logs of its root).
func CloseOutcomeLogs(root string) {
	prefix := logKey(root)
	openLogs.Lock()
	defer openLogs.Unlock()
	for k, l := range openLogs.m {
		if k == prefix || strings.HasPrefix(k, prefix+string(filepath.Separator)) {
			_ = l.Close()
			delete(openLogs.m, k)
		}
	}
}

// Append writes one record and returns its Seq. Seq (a strictly increasing nanosecond clock), T and, for a stored principal, Epoch are filled in when the
// record does not carry them. Errors are returned; callers that must never fail a turn over the log ignore them.
func (o *OutcomeLog) Append(rec models.Outcome) (uint64, error) {
	if rec.Kind < models.OutcomeRecall || rec.Kind > models.OutcomeJudge {
		return 0, errors.New("store: outcome without a valid kind")
	}
	if rec.Seq == 0 {
		rec.Seq = nextSeq()
	}
	if rec.T == 0 {
		rec.T = time.Now().Unix()
	}
	if rec.Epoch == 0 && o.pm != nil && o.pm.Scope != nil {
		rec.Epoch = o.pm.Scope.Epoch()
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return 0, err
	}
	defer o.lock()()
	l, err := o.open(true)
	if err != nil {
		return 0, err
	}
	_, err = l.Append(uint8(rec.Kind), b)
	return rec.Seq, err
}

// CreateOutcome records a verified tool result: the task as the user worded it, the call (normalised), the verified class and the blocks the call was
// based on. member is the writer of the request (0 = unknown).
func (o *OutcomeLog) CreateOutcome(task, call string, class models.OutcomeClass, refs []uint64, member uint32) (uint64, error) {
	task, call = strings.TrimSpace(task), models.NormalizeCall(call)
	if task == "" || call == "" {
		return 0, errors.New("store: a tool outcome needs a task and a call")
	}
	if !class.Valid() {
		return 0, errors.New("store: unknown outcome class " + strconv.Quote(string(class)))
	}
	return o.Append(models.Outcome{Kind: models.OutcomeTool, Task: task, Call: call, Class: class, Refs: refs, Member: member})
}

// JudgeOutcome records the user's verdict (+1 good, -1 bad) about the record of: Seq of that record, 0 = the newest earlier one.
func (o *OutcomeLog) JudgeOutcome(of uint64, verdict int8, member uint32) (uint64, error) {
	if verdict != 1 && verdict != -1 {
		return 0, errors.New("store: a judgement is +1 or -1")
	}
	return o.Append(models.Outcome{Kind: models.OutcomeJudge, Judge: verdict, Of: of, Member: member})
}

// Scan calls fn for the records at or after the mark, in write order, and returns the mark right behind the last record fn accepted (fn returning
// false stops after that record). A mark of an older generation (the log was rewritten by a rollback) restarts at the beginning and reset is true.
// Only the part of the log after the mark is read.
func (o *OutcomeLog) Scan(from OutcomeMark, fn func(models.Outcome) bool) (next OutcomeMark, reset bool, err error) {
	defer o.lock()()
	l, err := o.open(false)
	if err != nil || l == nil {
		return from, false, err
	}

	g := o.gen()
	if from.Gen != g {
		reset = from != (OutcomeMark{})
		from = OutcomeMark{Gen: g}
	}
	next = from
	err = l.ScanFrom(seglog.Loc{Seg: from.Seg, Off: from.Off}, func(r seglog.Record) bool {
		var rec models.Outcome
		if json.Unmarshal(r.Payload, &rec) == nil {
			if !fn(rec) {
				a := l.After(r.Loc)
				next.Seg, next.Off = a.Seg, a.Off
				return false
			}
		}
		a := l.After(r.Loc)
		next.Seg, next.Off = a.Seg, a.Off
		return true
	})
	return next, reset, err
}

// All returns every record (tests, reports and small logs; the worker uses Scan with its watermark).
func (o *OutcomeLog) All() []models.Outcome {
	var out []models.Outcome
	_, _, _ = o.Scan(OutcomeMark{}, func(r models.Outcome) bool { out = append(out, r); return true })
	return out
}

// Revert rewrites the log for a rollback plan, dropping (a) records written after the cut (by epoch; records without an epoch by time), (b) the records
// of the removed contributor, (c) records whose evidence blocks were removed (also the promoted copies that were retracted) and (d) judgements of
// dropped records. It returns the number of records dropped; with none the log stays as it is. A rewrite starts a new generation.
func (o *OutcomeLog) Revert(p *models.RollbackPlan) (int, error) {
	removed := p.RemovedSet()
	for _, r := range p.PromotedRefs {
		removed[models.Ref(r)] = true
	}
	defer o.lock()()
	l, err := o.open(false)
	if err != nil || l == nil {
		return 0, err
	}
	var all []models.Outcome
	if err := l.Scan(func(r seglog.Record) bool {
		var rec models.Outcome
		if json.Unmarshal(r.Payload, &rec) == nil {
			all = append(all, rec)
		}
		return true
	}); err != nil {
		return 0, err
	}
	if err := o.Close(); err != nil { // the rewrite replaces the directory: the handle goes first
		return 0, err
	}
	drop := map[uint64]bool{}
	for _, r := range all {
		switch {
		case p.HasCut && r.Epoch > p.CutSeq:
			drop[r.Seq] = true
		case p.HasCut && r.Epoch == 0 && p.CutTimeMs > 0 && r.T > p.CutTimeMs/1000+1:
			drop[r.Seq] = true
		case p.Member != 0 && r.Member == p.Member && (p.SinceMs == 0 || r.T*1000 >= p.SinceMs):
			drop[r.Seq] = true
		case r.Touches(removed):
			drop[r.Seq] = true
		}
	}
	for _, r := range all { // a judgement of a dropped record goes with it
		if r.Kind == models.OutcomeJudge && r.Of != 0 && drop[r.Of] {
			drop[r.Seq] = true
		}
	}
	if len(drop) == 0 {
		return 0, nil
	}
	gen := o.gen() + 1
	nl, err := seglog.Open(o.dir+".new", seglog.Options{Align: 1, SegmentBytes: outcomeSegBytes})
	if err != nil {
		return 0, err
	}
	for _, r := range all {
		if drop[r.Seq] {
			continue
		}
		b, _ := json.Marshal(r)
		if _, err := nl.Append(uint8(r.Kind), b); err != nil {
			_ = nl.Close()
			return 0, err
		}
	}
	if err := nl.Close(); err != nil {
		return 0, err
	}
	if err := os.WriteFile(filepath.Join(o.dir+".new", genFile), []byte(strconv.FormatUint(gen, 10)), 0o600); err != nil {
		return 0, err
	}
	_ = os.RemoveAll(o.dir + ".old")
	if err := os.Rename(o.dir, o.dir+".old"); err != nil {
		return 0, err
	}
	if err := os.Rename(o.dir+".new", o.dir); err != nil {
		_ = os.Rename(o.dir+".old", o.dir)
		return 0, err
	}
	_ = os.RemoveAll(o.dir + ".old")
	return len(drop), nil
}

// Watermarks: a consumer of the log remembers how far it got in a small file in a directory NEXT to the log (<log>-marks). A rewrite of the log (rollback)
// starts a new generation, the saved mark carries the old one, and Scan recognises it as stale (reset) instead of silently skipping or repeating records.
const (
	WatermarkAffinity = "affinity" // the use-channel / combiner learning (learn.go)
	WatermarkTraining = "training" // the training-set builder of the worker
)

func (o *OutcomeLog) watermarkPath(name string) string {
	return filepath.Join(o.dir+"-marks", name+".json")
}

// Watermark returns the saved position of the named consumer (the zero mark when none was saved).
func (o *OutcomeLog) Watermark(name string) OutcomeMark {
	var m OutcomeMark
	if o.dir == "" {
		return m
	}
	if b, err := os.ReadFile(o.watermarkPath(name)); err == nil {
		_ = json.Unmarshal(b, &m)
	}
	return m
}

// SetWatermark saves the position of the named consumer.
func (o *OutcomeLog) SetWatermark(name string, m OutcomeMark) error {
	if o.dir == "" {
		return errNoOutcomeDir
	}
	if err := os.MkdirAll(o.dir+"-marks", 0o750); err != nil {
		return err
	}
	b, _ := json.Marshal(m)
	p := o.watermarkPath(name)
	if err := os.WriteFile(p+".tmp", b, 0o600); err != nil {
		return err
	}
	return os.Rename(p+".tmp", p)
}

// ClearWatermark forgets the position of the named consumer (it starts at the beginning of the log again).
func (o *OutcomeLog) ClearWatermark(name string) {
	if o.dir != "" {
		_ = os.Remove(o.watermarkPath(name))
	}
}

var errNoOutcomeDir = errors.New("store: this memory has no directory for an outcome log")

// Generation is the generation of the log: it grows with every rewrite (rollback). A mark with another generation is stale.
func (o *OutcomeLog) Generation() uint64 {
	if o.dir == "" {
		return 0
	}
	return o.gen()
}
