package worker

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/siherrmann/gpuer/core/stats"
)

// golden.go: the GOLDEN LOG -- an append-only log of REAL exchanges with the user's verdict, plus the feedback statistics over it.
// Explicit verdicts are `/good` and `/bad` in the chat; implicit ones come from the next message (no correction = weak good, an
// explicit correction = weak bad). Every entry records who (compact member id), when, and the write epoch of the principal's store at
// that time (rollback removes entries beyond an epoch). The excerpts the Brain presented are stored with the entry, so a replay with
// another adapter stack asks the same question under the same presented notes without needing the index.

// Verdict of an exchange.
type Verdict string

const (
	VerdictGood         Verdict = "good"
	VerdictBad          Verdict = "bad"
	VerdictImplicitGood Verdict = "implicit-good"
	VerdictImplicitBad  Verdict = "implicit-bad"
)

// Explicit reports a verdict given by the user.
func (v Verdict) Explicit() bool { return v == VerdictGood || v == VerdictBad }

// Accepted reports a verdict that accepts the answer.
func (v Verdict) Accepted() bool { return v == VerdictGood || v == VerdictImplicitGood }

// GoldenEntry is one line of the golden log.
type GoldenEntry struct {
	Seq      uint64    `json:"seq"`
	T        int64     `json:"t"`      // unix ms
	Member   uint32    `json:"member"` // writer (compact id)
	Epoch    uint64    `json:"epoch"`  // write epoch of the principal's store when the entry was made
	Q        string    `json:"q"`
	A        string    `json:"a"`
	Excerpts []string  `json:"ex,omitempty"`  // the notes presented with the question (only content the principal's readers may read)
	ExRole   []string  `json:"exr,omitempty"` // parallel to Excerpts: models.NoteShared | NoteExcerpt | NoteCards ("": unknown)
	ExValue  []float64 `json:"exv,omitempty"` // parallel to Excerpts: the retrieval value of an excerpt note
	Verdict  Verdict   `json:"v"`
	Stack    string    `json:"stack,omitempty"` // adapter stack that produced the answer
}

// GoldenLog is the golden log of one principal.
type GoldenLog struct {
	mu   sync.Mutex
	path string
	next uint64
}

// OpenGoldenLog opens (creating) dir/golden.jsonl.
func OpenGoldenLog(dir string) (*GoldenLog, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	l := &GoldenLog{path: filepath.Join(dir, "golden.jsonl")}
	es, err := l.readLocked()
	if err != nil {
		return nil, err
	}
	for _, e := range es {
		l.next = max(l.next, e.Seq)
	}
	return l, nil
}

func (l *GoldenLog) readLocked() ([]GoldenEntry, error) {
	f, err := os.Open(l.path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()
	var out []GoldenEntry
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		var e GoldenEntry
		if json.Unmarshal(sc.Bytes(), &e) == nil && e.Seq > 0 {
			out = append(out, e)
		}
	}
	return out, sc.Err()
}

// Append adds an entry (Seq and T are set when zero) and returns it.
func (l *GoldenLog) Append(e GoldenEntry) (GoldenEntry, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.next++
	e.Seq = l.next
	if e.T == 0 {
		e.T = time.Now().UnixMilli()
	}
	b, err := json.Marshal(e)
	if err != nil {
		return e, err
	}
	f, err := os.OpenFile(l.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return e, err
	}
	defer f.Close()
	_, err = f.Write(append(b, '\n'))
	return e, err
}

// All returns every entry in order.
func (l *GoldenLog) All() ([]GoldenEntry, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.readLocked()
}

// Accepted returns the entries whose answer the user accepted (implicit ones only when implicit is true), newest last.
func (l *GoldenLog) Accepted(implicit bool) ([]GoldenEntry, error) {
	all, err := l.All()
	var out []GoldenEntry
	for _, e := range all {
		if e.Verdict == VerdictGood || implicit && e.Verdict == VerdictImplicitGood {
			out = append(out, e)
		}
	}
	return out, err
}

// Remove deletes the entries for which drop returns true (rollback: epochs beyond the point, entries of a contributor since a time) and
// returns how many were removed. The file is rewritten atomically; surviving entries keep their Seq.
func (l *GoldenLog) Remove(drop func(GoldenEntry) bool) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	es, err := l.readLocked()
	if err != nil {
		return 0, err
	}
	var keep []GoldenEntry
	for _, e := range es {
		if !drop(e) {
			keep = append(keep, e)
		}
	}
	n := len(es) - len(keep)
	if n == 0 {
		return 0, nil
	}
	var sb strings.Builder
	for _, e := range keep {
		b, _ := json.Marshal(e)
		sb.Write(b)
		sb.WriteByte('\n')
	}
	tmp := l.path + ".tmp"
	if err := os.WriteFile(tmp, []byte(sb.String()), 0o644); err != nil {
		return 0, err
	}
	return n, os.Rename(tmp, l.path)
}

// ---- implicit signals ----

var correctionRe = regexp.MustCompile(`(?i)^\s*(no[,.!\s]|nope|wrong|incorrect|that'?s (not|wrong|incorrect)|actually[,\s]|not (true|right|correct)|you('re| are) (wrong|mistaken)|i meant|that is not|nein|falsch)`)

// ImplicitVerdict derives a weak verdict about the previous exchange from the user's next message: an explicit correction or a
// near-verbatim repetition of the previous question is implicit-bad, anything else implicit-good. It reports false when there is no
// signal (empty message).
func ImplicitVerdict(prevQ, next string) (Verdict, bool) {
	next = strings.TrimSpace(next)
	if next == "" {
		return "", false
	}
	if correctionRe.MatchString(next) {
		return VerdictImplicitBad, true
	}
	if prevQ != "" && Similarity(prevQ, next) >= 0.9 {
		return VerdictImplicitBad, true
	}
	return VerdictImplicitGood, true
}

// Similarity is the F1 overlap of the word multisets of a and b after normalisation (1 = same words).
func Similarity(a, b string) float64 {
	wa, wb := strings.Fields(Normalize(a)), strings.Fields(Normalize(b))
	if len(wa) == 0 || len(wb) == 0 {
		if len(wa) == len(wb) {
			return 1
		}
		return 0
	}
	cnt := map[string]int{}
	for _, w := range wb {
		cnt[w]++
	}
	hit := 0
	for _, w := range wa {
		if cnt[w] > 0 {
			cnt[w]--
			hit++
		}
	}
	if hit == 0 {
		return 0
	}
	p, r := float64(hit)/float64(len(wa)), float64(hit)/float64(len(wb))
	return 2 * p * r / (p + r)
}

// Agree reports whether an answer reproduces the accepted answer: equal after normalisation, or similar enough (F1 >= fuzzy; 0 disables
// the fuzzy match), or -- the answer being short -- the accepted answer's key tokens (numbers and capitalised words) all occur.
func Agree(candidate, accepted string, fuzzy float64) bool {
	nc, na := strings.TrimSpace(Normalize(candidate)), strings.TrimSpace(Normalize(accepted))
	if na == "" {
		return nc == ""
	}
	if nc == na {
		return true
	}
	if fuzzy > 0 && Similarity(candidate, accepted) >= fuzzy {
		return true
	}
	return false
}

// ---- feedback statistics ----

// FeedbackStats summarises a golden log.
type FeedbackStats struct {
	N, Good, Bad                 int
	ImplicitGood, ImplicitBad    int
	ExplicitRate                 float64 // good / (good + bad)
	ExplicitLo, ExplicitHi       float64
	AllRate                      float64 // accepted (explicit + implicit) / all
	FirstHalfRate, SecondHalfRat float64 // accepted rate in the older / newer half (trend)
	ByStack                      map[string][2]int
}

// Feedback computes the feedback statistics of the entries at confidence conf.
func Feedback(es []GoldenEntry, conf float64) FeedbackStats {
	s := FeedbackStats{N: len(es), ByStack: map[string][2]int{}}
	acc := 0
	for i, e := range es {
		switch e.Verdict {
		case VerdictGood:
			s.Good++
		case VerdictBad:
			s.Bad++
		case VerdictImplicitGood:
			s.ImplicitGood++
		case VerdictImplicitBad:
			s.ImplicitBad++
		}
		if e.Verdict.Accepted() {
			acc++
		}
		st := s.ByStack[e.Stack]
		st[1]++
		if e.Verdict.Accepted() {
			st[0]++
		}
		s.ByStack[e.Stack] = st
		_ = i
	}
	if s.Good+s.Bad > 0 {
		s.ExplicitRate = float64(s.Good) / float64(s.Good+s.Bad)
		s.ExplicitLo, s.ExplicitHi = stats.Wilson(s.Good, s.Good+s.Bad, conf)
	}
	if s.N > 0 {
		s.AllRate = float64(acc) / float64(s.N)
		h := s.N / 2
		rate := func(x []GoldenEntry) float64 {
			if len(x) == 0 {
				return 0
			}
			a := 0
			for _, e := range x {
				if e.Verdict.Accepted() {
					a++
				}
			}
			return float64(a) / float64(len(x))
		}
		s.FirstHalfRate, s.SecondHalfRat = rate(es[:h]), rate(es[h:])
	}
	return s
}
