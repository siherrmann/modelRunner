package worker

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// training.go (W6, P5b): the training set of a learning cycle, built from REAL data only. There is no synthetic curriculum and no synthetic mix; the sources
// are the principal's own:
//
//	tool       rejection-sampled tool traces: the task the user gave and the call that was VERIFIED (class ok), never a failure (traces.go)
//	answer     the exchanges the user accepted explicitly (/good), presented the way the Brain presents them (golden log)
//	nexttext   next text on real units, retrieval-supported: the model reads the excerpts of related units (the notes frame) and continues the unit
//	cloze      a masked continuation of a real unit (the same task as the cloze monitor, on units that are NOT in the frozen set)
//	replay     a sample of the previous training set: the real data stays in the mix so training on its own output never takes over
//	anchor     self-distillation: the base model's own valid calls on the tool prompts, a format anchor against drift
//
// The examples are model-free text; the Fitter (brain) renders chat kinds with the chat template and hands the plain kinds to the trainer as they are.

// ExampleKind names the source of an example.
type ExampleKind string

const (
	ExTool     ExampleKind = "tool"
	ExAnswer   ExampleKind = "answer"
	ExNextText ExampleKind = "nexttext"
	ExCloze    ExampleKind = "cloze"
	ExReplay   ExampleKind = "replay"
	ExAnchor   ExampleKind = "anchor"
)

// TrainExample is one training example. A chat example has a Prompt (the user message) and an Answer (trained); a plain example has a Prefix (read, not trained)
// and an Answer (trained).
type TrainExample struct {
	Kind   ExampleKind `json:"kind"`
	Prompt string      `json:"prompt,omitempty"`
	Prefix string      `json:"prefix,omitempty"`
	Answer string      `json:"answer"`
	Unit   uint64      `json:"unit,omitempty"`   // the real unit the example was cut from
	Member uint32      `json:"member,omitempty"` // the contributor whose data it is
}

// Chat reports whether the example is rendered with the chat template.
func (e TrainExample) Chat() bool { return e.Prompt != "" }

// TrainingSet is the examples of one cycle with their provenance.
type TrainingSet struct {
	Examples     []TrainExample
	Hash         string
	Counts       map[ExampleKind]int
	Contributors map[uint32]bool
}

// Seal fixes Hash, Counts and Contributors from the examples.
func (t *TrainingSet) Seal() {
	h := sha256.New()
	t.Counts, t.Contributors = map[ExampleKind]int{}, map[uint32]bool{}
	for _, e := range t.Examples {
		fmt.Fprintf(h, "%s\x00%s\x00%s\x00%s\x01", e.Kind, e.Prompt, e.Prefix, e.Answer)
		t.Counts[e.Kind]++
		if e.Member != 0 {
			t.Contributors[e.Member] = true
		}
	}
	t.Hash = hex.EncodeToString(h.Sum(nil)[:8])
}

// Real counts the examples that are not replays or anchors (the new real data of the cycle).
func (t *TrainingSet) Real() int {
	n := 0
	for _, e := range t.Examples {
		if e.Kind != ExReplay && e.Kind != ExAnchor {
			n++
		}
	}
	return n
}

// BuildOpts are the knobs of the example builders.
type BuildOpts struct {
	ToolPrompt func(task string) string                        // the user message of a tool task (default: the task)
	Present    func(excerpts []string, question string) string // the notes frame of the Brain (caller.PresentNotes); default: excerpts then question
	Neighbors  func(u PrincipalUnit) []string                  // excerpts of OTHER units related to u (nil / empty: next text without context)
	Held       map[uint64]bool                                 // units that must not be trained on (the frozen cloze set)
	MaxUnits   int                                             // real units per cycle, newest first (400)
	ChunkWords int                                             // words of one next-text chunk (180)
	MinWords   int                                             // chunks shorter than this are skipped (12)
	ClozeWords int                                             // words masked at the end of a cloze item (14)
	ClozeEvery int                                             // every n-th chunk also gives a cloze item (3)
}

func (o *BuildOpts) fill() {
	if o.ToolPrompt == nil {
		o.ToolPrompt = func(t string) string { return t }
	}
	if o.Present == nil {
		o.Present = func(ex []string, q string) string {
			return strings.Join(append(append([]string(nil), ex...), q), "\n\n")
		}
	}
	if o.MaxUnits <= 0 {
		o.MaxUnits = 400
	}
	if o.ChunkWords <= 0 {
		o.ChunkWords = 180
	}
	if o.MinWords <= 0 {
		o.MinWords = 12
	}
	if o.ClozeWords <= 0 {
		o.ClozeWords = 14
	}
	if o.ClozeEvery <= 0 {
		o.ClozeEvery = 3
	}
}

// ToolExamples turns selected traces (SelectTraces) into chat examples: prompt = the task, answer = the verified call.
func ToolExamples(ts []Trace, o BuildOpts) []TrainExample {
	o.fill()
	var out []TrainExample
	for _, t := range ts {
		out = append(out, TrainExample{Kind: ExTool, Prompt: o.ToolPrompt(t.Task), Answer: t.Call, Member: t.Member})
	}
	return out
}

// AnswerExamples turns the accepted exchanges of the golden log (explicit /good only) into chat examples, presented as the Brain presents them. mayTrain
// (optional) filters by contributor.
func AnswerExamples(es []GoldenEntry, o BuildOpts, mayTrain func(member uint32) bool) []TrainExample {
	o.fill()
	var out []TrainExample
	for _, e := range es {
		if e.Verdict != VerdictGood || strings.TrimSpace(e.A) == "" || (e.Member != 0 && mayTrain != nil && !mayTrain(e.Member)) {
			continue
		}
		out = append(out, TrainExample{Kind: ExAnswer, Prompt: o.Present(e.Excerpts, e.Q), Answer: strings.TrimSpace(e.A), Member: e.Member})
	}
	return out
}

func chunkWords(s string, n int) []string {
	w := strings.Fields(s)
	var out []string
	for i := 0; i < len(w); i += n {
		out = append(out, strings.Join(w[i:min(i+n, len(w))], " "))
	}
	return out
}

// UnitExamples cuts next-text and cloze examples out of the principal's real units: only units of contributors whose training flag is set, only what the user
// wrote (the assistant's own words are model output), newest first, never a unit of the frozen cloze set.
func UnitExamples(units []PrincipalUnit, o BuildOpts) []TrainExample {
	o.fill()
	var out []TrainExample
	used := 0
	for i := len(units) - 1; i >= 0 && used < o.MaxUnits; i-- {
		u := units[i]
		if !u.Train || o.Held[u.Ref] {
			continue
		}
		var ctx []string
		if o.Neighbors != nil {
			ctx = o.Neighbors(u)
		}
		any := false
		for _, span := range UserAuthored(u.Text) {
			for ci, piece := range chunkWords(span, o.ChunkWords) {
				words := strings.Fields(piece)
				if len(words) < o.MinWords {
					continue
				}
				any = true
				ex := TrainExample{Kind: ExNextText, Answer: piece, Unit: u.Ref, Member: u.Member}
				if len(ctx) > 0 {
					ex.Prefix = o.Present(ctx, "")
				}
				out = append(out, ex)
				if (ci+intconv.To[int](u.Ref))%o.ClozeEvery == 0 && len(words) >= 2*o.ClozeWords {
					cut := len(words) - o.ClozeWords
					out = append(out, TrainExample{Kind: ExCloze, Prefix: strings.Join(words[:cut], " "), Answer: " " + strings.Join(words[cut:], " "), Unit: u.Ref, Member: u.Member})
				}
			}
		}
		if any {
			used++
		}
	}
	return out
}

// ReplayExamples samples n examples of the previous training set (deterministic for a seed), marked as replay; anchors of the previous set are not replayed
// (they are made fresh).
func ReplayExamples(prev []TrainExample, n int, seed int64) []TrainExample {
	var pool []TrainExample
	for _, e := range prev {
		if e.Kind != ExAnchor {
			pool = append(pool, e)
		}
	}
	if len(pool) == 0 || n <= 0 {
		return nil
	}
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	rng.Shuffle(len(pool), func(i, j int) { pool[i], pool[j] = pool[j], pool[i] })
	if len(pool) > n {
		pool = pool[:n]
	}
	for i := range pool {
		pool[i].Kind = ExReplay
	}
	return pool
}

// AnchorExamples is the self-distillation anchor: the base model (stack base, no principal adapter) answers the tool prompts of some tasks, and the answers
// that are valid calls become examples. valid is the schema check of the tool grammar. The answers are the model's own: they only anchor the format, the
// knowledge in the examples comes from the real traces.
func AnchorExamples(ctx context.Context, m Measurer, tasks []string, o BuildOpts, valid func(call string) bool, max int) ([]TrainExample, error) {
	o.fill()
	if len(tasks) > max {
		tasks = tasks[:max]
	}
	if len(tasks) == 0 {
		return nil, nil
	}
	ps := make([]Prompt, len(tasks))
	for i, t := range tasks {
		ps[i] = Prompt{Question: o.ToolPrompt(t)}
	}
	ans, err := m.Answer(ctx, StackBase, ps)
	if err != nil {
		return nil, err
	}
	var out []TrainExample
	for i, a := range ans {
		if i >= len(tasks) {
			break
		}
		if c := ExtractCall(a); c != "" && (valid == nil || valid(c)) {
			out = append(out, TrainExample{Kind: ExAnchor, Prompt: ps[i].Question, Answer: c})
		}
	}
	return out, nil
}

// lastTrainPath is where the examples of the previous cycle are kept for the replay.
func lastTrainPath(dir string) string { return filepath.Join(dir, "last-train.json") }

// SaveLastTraining keeps the examples of a cycle (not the anchors) for the next replay.
func SaveLastTraining(dir string, es []TrainExample) error {
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return err
	}
	var keep []TrainExample
	for _, e := range es {
		if e.Kind != ExAnchor {
			keep = append(keep, e)
		}
	}
	b, err := json.Marshal(keep)
	if err != nil {
		return err
	}
	return os.WriteFile(lastTrainPath(dir), b, 0o600)
}

// LoadLastTraining returns the examples kept by SaveLastTraining (nil when there are none).
func LoadLastTraining(dir string) []TrainExample {
	b, err := os.ReadFile(lastTrainPath(dir))
	if err != nil {
		return nil
	}
	var es []TrainExample
	_ = json.Unmarshal(b, &es)
	return es
}

// Shuffle orders the examples deterministically (seeded) so the trainer does not see one source after the other.
func (t *TrainingSet) Shuffle(seed int64) {
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	rng.Shuffle(len(t.Examples), func(i, j int) { t.Examples[i], t.Examples[j] = t.Examples[j], t.Examples[i] })
}

// ScopeNeighbors returns the retrieval of the next-text examples: the excerpts (at most maxWords words each) of the k blocks of the principal's own store
// that are lexically closest (BM25) to the block of the unit, the unit itself left out. It reads only content the principal's readers may read.
func ScopeNeighbors(sc *store.Scope, decode func([]int32) (string, error), k, maxWords int) func(u PrincipalUnit) []string {
	return func(u PrincipalUnit) []string {
		b, err := sc.ReadBlock(models.Ref(u.Ref))
		if err != nil {
			return nil
		}
		var out []string
		for _, h := range sc.LexSearch(b.Tokens, k+1) {
			if uint64(h.Ref) == u.Ref || len(out) >= k {
				continue
			}
			nb, err := sc.ReadBlock(h.Ref)
			if err != nil {
				continue
			}
			txt, err := decode(nb.Tokens)
			if err != nil {
				continue
			}
			if w := strings.Fields(txt); len(w) > maxWords {
				txt = strings.Join(w[:maxWords], " ")
			}
			if txt = strings.TrimSpace(txt); txt != "" {
				out = append(out, txt)
			}
		}
		return out
	}
}
