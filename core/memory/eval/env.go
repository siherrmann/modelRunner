package eval

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/brain"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// env.go: what a run shares: the output, the options of all suites, the model (loaded once, lazily) and the way the brain is opened. The caller
// (the facade's EvaluateMemory, which owns the loaded model and the device options) fills the function fields; tests fill them with a tiny model.

// Options are the parameters of all suites in one flat set (the command binds one flag per field). The defaults (DefaultOptions) are the parameters of the
// final measurement: every suite (Select("all")).
type Options struct {
	Root string // the modelrunner module root (RepoRoot) the real material comes from (docs, Go source, frozen corpus); coder's tool grammar is read next to it
	Data string // scratch root of the memory directories (can be deleted afterwards; empty: memory-eval below the system temp directory)
	Dir  string // memory directory of the recall suite (empty: fresh temp directories)
	Seed int64  // seed of the synthetic worlds and the question selection

	Slots  int // per-sequence context slots of the loaded model (0 = 4096)
	MaxNew int // tokens generated per recall question
	AnsNew int // tokens generated per answer of the overview / tools / learn / spec suites

	// recall
	Cases        []string // needle | global | isolation
	StreamTokens int      // approximate tokens of the synthetic conversation
	Facts        int      // facts stated in the conversation
	Sheets       int      // fact sheets of the global corpus
	Questions    int      // global questions
	Corpus       []string // text file glob(s) the filler conversation is cut from (default: the frozen baseline/endless-corpus.txt)
	Baseline     string   // full-context control: none | full
	BaselineMax  int      // largest stream (tokens) the full-context control is run for
	Reuse        bool     // reuse an existing memory directory instead of rebuilding the stream / corpus
	SheetsFrom   int      // global: skip the first N sheets when ingesting (resume)

	// overview
	Fractions     []float64 // fractions of the files ingested (growth curve)
	PerKind       int       // questions per kind
	IdleSummaries int       // idle summaries written before the summary arm (0 = no summary arm)
	MapWords      int       // word budget of the orientation map of the map arm (0 = no map arm)
	DiaryIdle     int       // history: idle summaries written after the diary ingest (0 = none)
	History       bool      // also the history part (generated diary: counting / aggregate questions over the stream)
	DiaryPoints   int       // history: point questions
	DiaryMonths   bool      // history: ask the mood of all twelve months (default two)

	// general
	Corpus2 string // directory tree of the second corpus (empty: the parent directory of Root, minus the repository itself)

	// paraphrase
	ParaSheets int // reference sheets ingested (the store the questions are retrieved from)
	ParaItems  int // questions (one per sheet)
	ParaNew    int // tokens generated per answer

	// tools
	ToolSeeds   []int64 // seeds of the task sets (the tasks of all seeds are pooled: n >= 200)
	ToolPerKind int     // tasks per kind and seed

	// learn
	AdapterFrom string // memory directory whose principal adapter of user "dev" the learn suite measures (needs --adapter-extra-rank); empty: no adapter arms
	UsageN      int    // exchanges of the usage phase before the re-evaluation
	MinGain     int    // items the full arm has to win over the learning-off control
	MinN        int    // items below which nothing is concluded

	// scale
	ScaleTokens int  // tokens ingested by the scale suite
	ScaleStruct bool // also build the emergent structure index
	DocBlocks   int  // blocks of 128 tokens per scale document
	CrashEvery  int  // crash matrix: every n-th file system operation (0 = no crash matrix)
	KillRounds  int  // kill test: rounds (0 = no kill test)

	// fluency
	Llama string // model of the LLaMA-family text check (empty: skipped)
}

// DefaultOptions are the parameters of the final measurement.
func DefaultOptions() Options {
	return Options{
		Root: ".", Llama: ".cache/SmolVLM-256M-Instruct-Q8_0.gguf", Seed: 1,
		MaxNew: 1000, AnsNew: 80,
		Cases: []string{"needle", "global", "isolation"}, StreamTokens: 12000, Facts: 8, Sheets: 400, Questions: 20, Baseline: "none", BaselineMax: 24000,
		Fractions: []float64{0.1, 0.25, 0.5, 1}, PerKind: 30, MapWords: 60, History: true, DiaryPoints: 4, DiaryIdle: 30,
		ToolSeeds: Seeds(1, 3), ToolPerKind: 30,
		ParaSheets: 120, ParaItems: 40, ParaNew: 160,
		UsageN: 60, MinGain: 5, MinN: 100,
		ScaleTokens: 10_000_000, ScaleStruct: true, DocBlocks: 32, CrashEvery: 8, KillRounds: 3,
	}
}

// Env is the environment of a run.
type Env struct {
	Out  io.Writer
	Opts Options
	Turn brain.TurnOptions
	// Model is the path of the model of the run ("" = none: the suites that need one are skipped).
	Model string
	// Load loads a model (slots: per-sequence context slots). The frame calls it for Model (once) and for the other paths of the fluency suite.
	Load func(path string, slots int) (*llm.ModelRunner, error)
	// Attach is called on every memory the frame opens (the principal adapter pool of the command; nil: none). AdapterDir names the memory directory whose
	// principal adapters the opened memory uses (empty: the command's own), AdapterOff attaches the pool with NO adapter (the base model through the same
	// pool): the AdapterOff arm of the learn suite sets them around OpenBrain.
	Attach     func(e *brain.Endless)
	AdapterDir string
	AdapterOff bool
	// ProcStats: working set / private bytes in MiB of this process (zeros where unsupported).
	ProcStats func() (wsMB, privMB float64, handles uint32)
	// Self is the command prefix that starts this program as a child (the cold-open measurement of the scale suite; nil: measured in process, marked warm).
	Self []string

	pipe *llm.ModelRunner
	seq  int
}

// NewEnv returns an environment printing to out with the default options.
func NewEnv(out io.Writer) *Env {
	if out == nil {
		out = io.Discard
	}
	return &Env{Out: out, Opts: DefaultOptions(), Turn: brain.DefaultTurnOptions()}
}

// Printf writes to the run output.
func (e *Env) Printf(format string, a ...any) { fmt.Fprintf(e.Out, format, a...) }

// HasModel reports whether a model was given and can be loaded.
func (e *Env) HasModel() bool { return e.Model != "" && e.Load != nil }

func (e *Env) slots() int {
	if e.Opts.Slots > 0 {
		return e.Opts.Slots
	}
	return 4096
}

// Pipe returns the pipeline of Model (loaded once).
func (e *Env) Pipe() (*llm.ModelRunner, error) {
	if e.pipe != nil {
		return e.pipe, nil
	}
	if !e.HasModel() {
		return nil, fmt.Errorf("--model is required")
	}
	p, err := e.Load(e.Model, e.slots())
	if err != nil {
		return nil, err
	}
	e.pipe = p
	return p, nil
}

// Close releases the loaded model.
func (e *Env) Close() {
	if e.pipe != nil {
		_ = e.pipe.Close()
		e.pipe = nil
	}
}

// OpenBrain opens the endless memory in dir with the turn options of the run.
func (e *Env) OpenBrain(pipe *llm.ModelRunner, dir string) (*brain.Endless, error) {
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return nil, err
	}
	b, err := e.Turn.Open(pipe, dir)
	if err != nil {
		return nil, err
	}
	if e.Attach != nil {
		e.Attach(b)
	}
	return b, nil
}

// Module is the module path of modelrunner: the go.mod that declares it marks the repository the suites read.
const Module = "github.com/siherrmann/modelrunner"

// RepoRoot is the repository the real material of the suites comes from: the nearest ancestor of dir (dir itself included) whose go.mod declares
// Module. The folder that holds it is the default second corpus (its sibling projects, see corpus2Root) and the home of coder's tool grammar.
func RepoRoot(dir string) (string, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", fmt.Errorf("repository root of %s: %w", dir, err)
	}
	for d := abs; ; d = filepath.Dir(d) {
		if b, err := os.ReadFile(filepath.Join(d, "go.mod")); err == nil && modulePath(b) == Module { // #nosec G304 -- the evaluation reads the repository and files the user names
			return d, nil
		}
		if filepath.Dir(d) == d {
			return "", fmt.Errorf("repository root of %s: no go.mod of %s above it: %w", dir, Module, os.ErrNotExist)
		}
	}
}

// FreshDir is an empty directory name below Opts.Data (removed if it exists).
func (e *Env) FreshDir(name string) string {
	d := filepath.Join(e.data(), name)
	_ = os.RemoveAll(d)
	return d
}

// TempDir is a new temporary directory below Opts.Data (not removed).
func (e *Env) TempDir(prefix string) (string, error) {
	_ = os.MkdirAll(e.data(), 0o750)
	e.seq++
	return os.MkdirTemp(e.data(), fmt.Sprintf("%s%d-%d-", prefix, e.seq, time.Now().Unix()%1000))
}

// path joins p below the repository root unless it is absolute.
func (e *Env) path(p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(e.Opts.Root, p)
}

// NewResult starts the result of a suite: its Print writes to the run output while the suite runs.
func (e *Env) NewResult(suite string) *Result {
	return &Result{Suite: suite, envOut: func(s string) { fmt.Fprint(e.Out, s) }}
}

// data is the scratch root of the memory directories.
func (e *Env) data() string {
	if e.Opts.Data == "" {
		return filepath.Join(os.TempDir(), "memory-eval")
	}
	return e.Opts.Data
}
