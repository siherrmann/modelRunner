package eval

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// MINER_TOOL is the grammar of a tiny miner tool in the format of the coder's .tool files (bin, cmd, rem, use, ask, arg lines).
const MINER_TOOL = `# miner tool
bin go tool miner
cmd query file : print a file
rem tier=listed
use reading a file
ask Show me FILE
arg filepath path req pos
arg from int =--from short=-f
arg limit int =--limit
arg raw bool =--raw
cmd query imports : print the imports of a file
rem tier=listed
arg filepath path req pos
cmd query outline : print the outline of a file
rem tier=listed
arg filepath path req pos
cmd query function : print a function
rem tier=listed
arg name string req pos
cmd query search : search the code base
rem tier=listed
arg pattern text req pos
cmd list : list a directory
rem tier=listed
arg dir path pos
cmd hidden : a command that is not listed
rem tier=hidden
arg x string
`

// FILE_TOOL is the grammar of a tiny file tool (every command of a "file" binary is offered).
const FILE_TOOL = `bin file
cmd open : open a file in the side panel
arg path path req pos
`

// putFile writes text to root/rel, creating the directories.
func putFile(t *testing.T, root, rel, text string) {
	t.Helper()
	p := filepath.Join(root, filepath.FromSlash(rel))
	require.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
	require.NoError(t, os.WriteFile(p, []byte(text), 0o644))
}

// useToolFixtures reads the tool grammar from MINER_TOOL and FILE_TOOL for this test instead of from a coder checkout next to modelrunner (CI has none).
func useToolFixtures(t *testing.T) {
	t.Helper()
	dir, old := t.TempDir(), toolFiles
	putFile(t, dir, "miner.tool", MINER_TOOL)
	putFile(t, dir, "file.tool", FILE_TOOL)
	toolFiles = []string{filepath.Join(dir, "miner.tool"), filepath.Join(dir, "file.tool")}
	t.Cleanup(func() { toolFiles = old })
}

// goSource renders a Go file of package pkg with the given imports and body.
func goSource(pkg string, imports []string, body string) string {
	var sb strings.Builder
	sb.WriteString("package " + pkg + "\n\n")
	for _, im := range imports {
		sb.WriteString("import \"" + im + "\"\n")
	}
	sb.WriteString("\n" + body)
	return sb.String()
}

// fakeRepo writes a small synthetic modelrunner repository with the layout the suites read (the Go directories of the overview, tools and spec
// suites, markdown documents with headings and numbered facts, the frozen filler corpus) next to the sibling projects the suites read beside it
// (coder with its tool grammar files, trainer, miner, gpuer: the second corpus) and returns the repository root.
func fakeRepo(t *testing.T) string {
	t.Helper()
	parent := t.TempDir()
	root := filepath.Join(parent, "modelrunner")
	putFile(t, root, "go.mod", "module "+Module+"\n\ngo 1.22\n")
	const mod = Module + "/"
	putFile(t, root, "core/memory/store/storeengine.go", goSource("store", nil,
		"// StoreEngine keeps blocks.\ntype StoreEngine struct{ n int }\n\n// OpenStoreEngine opens a store.\nfunc OpenStoreEngine() *StoreEngine { return &StoreEngine{} }\n\n"+
			"// WriteBlocks writes blocks.\nfunc (s *StoreEngine) WriteBlocks() { s.n++; CompactSegments() }\n\n// CompactSegments compacts.\nfunc CompactSegments() {}\n"))
	putFile(t, root, "core/memory/store/storeengine_test.go", "package store\n\nimport \"testing\"\n\nfunc TestOpenStoreEngine(t *testing.T) {}\n\nfunc BenchmarkWrite(b *testing.B) {}\n\nfunc helper() {}\n")
	putFile(t, root, "core/memory/store/segments.go", goSource("store", nil, "// SegmentIndex indexes segments.\ntype SegmentIndex[T any] struct{ v T }\n\nfunc (s *SegmentIndex[T]) Lookup() { CompactSegments() }\n\nfunc ReadSegmentHeader() { CompactSegments() }\n"))
	putFile(t, root, "core/memory/store/journal.go", goSource("store", []string{"fmt"}, "func ReplayJournalTail() { fmt.Println(1); CompactSegments(); OpenStoreEngine() }\n"))
	putFile(t, root, "core/memory/store/gen.pb.go", "package store\n\nfunc Generated() {}\n")
	putFile(t, root, "core/memory/store/broken.go", "package store\n\nfunc broken( {\n")
	putFile(t, root, "core/memory/brain/brainturns.go", goSource("brain", []string{mod + "core/memory/store", "fmt"},
		"// BrainTurnRunner runs turns.\ntype BrainTurnRunner struct{}\n\nfunc RunBrainTurns() { store.OpenStoreEngine(); store.CompactSegments(); ReplayAllTurns(); fmt.Println() }\n\nvar counter = 1\n"))
	putFile(t, root, "core/memory/brain/brainreplay.go", goSource("brain", []string{mod + "core/memory/store"},
		"func ReplayAllTurns() { store.ReplayJournalTail(); store.ReadSegmentHeader() }\n\nfunc (BrainTurnRunner) StartTurn() { RunBrainTurns() }\n"))
	putFile(t, root, "core/memory/worker/workerjobs.go", goSource("worker", nil,
		"type WorkerJobQueue struct{}\n\ntype WorkerJobState int\n\ntype WorkerJobResult struct{}\n\nfunc ScheduleWorkerJob() { DrainWorkerQueue() }\n\n"+
			"func CancelWorkerJob() { DrainWorkerQueue() }\n\nfunc DrainWorkerQueue() {}\n\nfunc RetryWorkerJob() {}\n"))
	putFile(t, root, "core/memory/mocks/skip.go", "package mocks\n\nfunc MockedThing() {}\n")
	putFile(t, root, "core/modalities/llm/llmrunner.go", goSource("llm", []string{mod + "core/memory/brain"}, "func LoadLanguageModel() { brain.RunBrainTurns() }\n"))
	putFile(t, root, "core/modalities/llm/llmagent.go", goSource("llm", []string{mod + "core/memory/brain", mod + "core/memory/store"},
		"func StartLanguageAgent() { brain.RunBrainTurns(); brain.ReplayAllTurns(); store.OpenStoreEngine() }\n\nfunc LanguageMainLoop() { StartLanguageAgent() }\n"))
	prose := strings.Repeat("The memory keeps every block of the stream on the disk and finds it again with a fast index over the stored tokens. ", 3)
	putFile(t, root, "README.md", "# The endless memory project overview\n\n"+prose+"\n\nThe store writes 4096 tokens into one segment before it compacts the journal of the active stream again.\n\n"+
		"## Layout and parts\n\n"+prose+"\n\n```\ncode fence 12345\n```\n\n| table | 77 |\n\nThe worker summarises 37 sessions every night while the model sleeps and the user is away.\n")
	putFile(t, root, "core/memory/docs/retrieval.md", "# Retrieval of stored knowledge blocks\n\n"+prose+"\n\nThe retrieval scores 250 candidate blocks with the lexical index before the reranker reads the best ones.\n\n"+
		"## Hierarchical summaries\n\nThe hierarchical summaries cover thousands of blocks and the hierarchical summaries are refreshed by the hierarchical worker.\n")
	putFile(t, root, "tests/short.md", "# Too short\n")
	var corpus strings.Builder
	for i := 0; corpus.Len() < 110000; i++ {
		fmt.Fprintf(&corpus, "the harbour master counts the ships number %d while the lazy dog sleeps in the warm sun of the afternoon. ", i)
	}
	putFile(t, root, FrozenCorpus, corpus.String())
	putFile(t, parent, "coder/core/tools/miner/miner.tool", MINER_TOOL)
	putFile(t, parent, "coder/core/tools/file.tool", FILE_TOOL)
	putFile(t, parent, "coder/core/coderloop.go", goSource("core", nil, "func CoderMainLoop() {}\n"))
	putFile(t, parent, "trainer/trainerloop.go", goSource("trainer", nil, "func TrainerEpochLoop() {}\n"))
	putFile(t, parent, "miner/minerquery.go", goSource("miner", nil, "func MinerQueryFile() {}\n"))
	putFile(t, parent, "gpuer/gpuerdevice.go", goSource("gpuer", nil, "func OpenGpuerDevice() {}\n"))
	return root
}

// modelEnv is an environment on the tiny Flint GGUF of llmtest on the CPU platform, with the synthetic repository of fakeRepo as its root and tiny sizes
// of every suite; the output goes to the returned buffer.
func modelEnv(t *testing.T) (*Env, *bytes.Buffer) {
	t.Helper()
	plats := llmtest.SupportedPlatforms(t)
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	var out bytes.Buffer
	env := NewEnv(&out)
	env.Model = path
	env.Load = func(p string, slots int) (*llm.ModelRunner, error) {
		return llm.NewModelRunner(p, llm.RunnerOptions{Platform: plats[0], KVQuant: "fp32", KVBudgetBytes: 64 << 20, KVCacheSeqs: 1, ContextLength: 1024})
	}
	o := &env.Opts
	o.Data = t.TempDir()
	o.Root = fakeRepo(t)
	o.MaxNew, o.AnsNew, o.ParaNew = 4, 4, 4
	o.StreamTokens, o.Facts, o.Sheets, o.Questions = 600, 2, 4, 2
	o.PerKind, o.Fractions, o.MapWords, o.History, o.DiaryPoints, o.DiaryIdle = 1, []float64{0.5, 1}, 0, false, 1, 0
	o.ToolSeeds, o.ToolPerKind, o.UsageN = []int64{1}, 1, 1
	o.ParaSheets, o.ParaItems = 8, 1
	o.Llama = ""
	env.Turn.MaxNew, env.Turn.Recall = 4, 1
	t.Cleanup(env.Close)
	return env, &out
}

// fileAt returns the path of a new empty file: a directory below it can never be made (the error paths of the memory directories).
func fileAt(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "file")
	require.NoError(t, os.WriteFile(p, nil, 0o644))
	return p
}

// metricOf returns the metric called name of r and whether it was recorded.
func metricOf(r *Result, name string) (Metric, bool) {
	for _, m := range r.Metrics {
		if m.Name == name {
			return m, true
		}
	}
	return Metric{}, false
}

// nilSuite is a suite whose Run returns no result, with the error err.
type nilSuite struct{ err error }

func (nilSuite) Name() string            { return "nil" }
func (nilSuite) Doc() string             { return "returns no result" }
func (nilSuite) NeedsModel() bool        { return false }
func (nilSuite) Thresholds() []Threshold { return nil }
func (nilSuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	return Fixture{Hash: "h"}, nil
}
func (s nilSuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) { return nil, s.err }
