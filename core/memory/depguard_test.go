package memory

// Import boundaries of the memory packages (REFACTORING-PLAN-memory.md, sections 0 and 3.2), checked on the source files of the
// modelrunner module (every build tag, tests included, imports only):
//
//	models               (W2) leaf: imports only the standard library and gpuer/** (the shared data types)
//	store                (W2.4) the ONE memory package (ex core/principals, core/store, filler/emergent, filler/segment, filler/ingest): imports only models, gpuer/** and the
//	                     standard library; the directories core/**, filler/emergent, filler/segment, filler/ingest do not exist any more (TestDepguardStoreHome)
//	filler/** worker/** caller/**   (W5: filler = write side, caller = read side, worker = background and maintenance work; TestDepguardFillerCallerHome, TestDepguardWorkerHome)
//	                     import only the standard library, gpuer/**, models, store and their OWN part (never another part, never llm, brain, eval, internal)
//	memory/**            never imports modelrunner outside memory (in particular never modalities/llm: only the app parts brain/eval/headstore wire it in)
//	                     The one exception is core/intconv, the checked integer conversion, which imports only the standard library.
//	gpuer/**             never imports modelrunner (enforced by gpuer/depguard)
//	training/**          the training engine imports no memory package (enforced by training/depguard_test.go: it imports only model and formats)
//
// internal/** is not restricted among the memory parts (it may use every part) but, like every directory, never imports modelrunner outside memory. The app parts brain/** (A5/W5.4:
// the turn loop of Endless and the implementations of the model interfaces Encoder/Detokenizer/Tokenizer/Generator/Replayer/AdapterSlots), eval/** (the evaluation frame) and
// headstore may use every part AND modalities/llm and the runtime packages of modelrunner (but never cmd/...). The memory has no command package of its own: the facade
// (package modelrunner, modelrunnerMemory.go and its siblings) wires it into the unified API and cmd/cli reaches it only through that API (TestDepguardCliGone).
// Negative probes of W5.4 (a temporary file in each directory, removed again): caller -> filler, filler -> caller, worker -> filler, worker -> caller,
// worker -> modalities/llm, worker -> brain, filler -> modalities/llm, store -> worker, models -> store are all reported; brain -> modalities/llm and eval -> modalities/llm are accepted.
//
// W2.4 merged principals, core/store, emergent, segment and ingest into the one package store; the prototype structure Layer (ex core/structure) lives in internal/p2b/layer
// (leafPackages: standard library, gpuer and models only).
// store still holds code of several parts (see splitPending). That is not an import violation, but it is listed explicitly so that the later split
// (W2.5/W2.6: Writer/Snapshot/Maintenance) has a checklist. Since W1 of memory V2 (removal of the KV/device reader, FlintMemory and the far-field pager) modalities/llm imports NO memory package at all;
// llmMayImport is empty and a new import fails the test.
//
// Run: cd modelrunner && go test -timeout 120s -count=1 -run Depguard ./memory/

import (
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

const (
	mrModule  = "github.com/siherrmann/modelrunner"
	memPrefix = mrModule + "/core/memory/"
	gpuerMod  = "github.com/siherrmann/gpuer"
	intconvPk = mrModule + "/core/intconv" // checked integer conversion: imports only the standard library, so every memory package may use it
)

// llmMayImport: the documented LEAF exceptions of the rule "core/modalities/llm never imports memory". Empty since W1 of memory V2: the device side
// (core/kvformat pool geometry/codec of FlintMemory, the far-field pager) was removed together with the KV reader. Direction: memory/brain -> modalities/llm -> gpuer,
// llm never knows the brain; the brain drives llm through BrainDrafter/AttachBrain, AdapterSlots/AdapterSource and BatchedExtras checkpoints.
var llmMayImport = map[string]string{}

// splitPending: packages moved WHOLE in P3 step A whose content belongs to several parts of the target tree. Informational only
// (a stale entry, i.e. a missing directory, fails the test). The split is mechanical work of P4/P4b/P4c.
var splitPending = map[string]string{
	"store":              "W2.4 union of the former core/principals, core/store, filler/emergent, filler/segment, filler/ingest; NOT split into packages (W2.5/W2.6 introduced the per-principal Memory with its Writer/Snapshot/Maintenance access types; the package split of filler/caller/worker is W5): Manager/Scope/Context own one state (compact.go, sealed.go, rollback.go (the worker part is the hook SetRollbackStages) and context.go (Retrieve/Feedback, ACL door) are MECHANISM, summary.go is SummarySpec, lexicon.go a private part of Scope); Memory (Append/AppendToken/Flush/linkUnit AND Retrieve/Seeds/Observe/Feedback share one state; the name stays taken until W3.5) and the unexported blockIndex (add/settle AND query/units/learn/summaries/grounded: reachable only through Memory.Writer/Snapshot/Maintenance, memory_access.go; Settle runs only when a Snapshot is taken, W2.6), Hier/mapview, Summarizer; segment.go (Segmenter, Tokenize, Embedder) and ingest.go (bulk ingest) are the filler parts of the same package; W5.1 moved the bulk ingest to filler (the segmenter/linker/title book stay: one state with the structure checkpoint); W2.5: the per-principal state of the brain (Memory = structure index + titles/summaries/learned side files + Stream + Outcomes, Maintenance.Revert (ex Manager.RevertDerived) and TruncateStream) moved in from brain",
	"internal/p2b/layer": "P2b-feature: prototype of the structure layer (Layer, ex core/structure); Unit/NodeStats live in models since W2.2; becomes the unified structure maths (3B)",
}

func moduleRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd() // modelrunner/core/memory
	if err != nil {
		t.Fatal(err)
	}
	root := filepath.Dir(filepath.Dir(wd))
	b, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil || !strings.Contains(string(b), "module "+mrModule) {
		t.Fatalf("%s is not the modelrunner module root", root)
	}
	return root
}

type pkgImports struct {
	dir     string // module-relative, slash separated
	imports map[string][]string
}

// scan returns, per directory (relative to root), the imports of every .go file (with the file names importing them).
func scan(t *testing.T, root string) map[string]*pkgImports {
	t.Helper()
	out := map[string]*pkgImports{}
	fset := token.NewFileSet()
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			n := d.Name()
			if p != root && (strings.HasPrefix(n, ".") || n == "testdata" || n == "vendor") {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(p, ".go") {
			return nil
		}
		f, err := parser.ParseFile(fset, p, nil, parser.ImportsOnly)
		if err != nil {
			t.Errorf("parse %s: %v", p, err)
			return nil
		}
		rel, _ := filepath.Rel(root, filepath.Dir(p))
		rel = filepath.ToSlash(rel)
		pi := out[rel]
		if pi == nil {
			pi = &pkgImports{dir: rel, imports: map[string][]string{}}
			out[rel] = pi
		}
		for _, im := range f.Imports {
			ip, _ := strconv.Unquote(im.Path.Value)
			pi.imports[ip] = append(pi.imports[ip], filepath.Base(p))
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// std reports whether an import path is part of the standard library (no dot in the first element).
func std(p string) bool {
	first := p
	if i := strings.IndexByte(p, '/'); i >= 0 {
		first = p[:i]
	}
	return !strings.Contains(first, ".")
}

func onlyTests(files []string) bool {
	for _, f := range files {
		if !strings.HasSuffix(f, "_test.go") {
			return false
		}
	}
	return true
}

func isGpuer(p string) bool { return p == gpuerMod || strings.HasPrefix(p, gpuerMod+"/") }

// part returns the top-level part of a memory-relative path ("core", "filler", ...).
func part(rel string) string {
	if i := strings.IndexByte(rel, '/'); i >= 0 {
		return rel[:i]
	}
	return rel
}

func TestDepguardMemoryBoundaries(t *testing.T) {
	root := moduleRoot(t)
	pkgs := scan(t, filepath.Join(root, "core/memory"))
	if len(pkgs) < 10 {
		t.Fatalf("only %d memory directories found", len(pkgs))
	}
	var bad []string
	for rel, pi := range pkgs {
		for ip, files := range pi.imports {
			if std(ip) || isGpuer(ip) {
				continue
			}
			if !strings.HasPrefix(ip, "github.com/siherrmann/") && onlyTests(files) {
				continue // third-party test helpers (testify) are fine in tests
			}
			if ip == intconvPk {
				continue
			}
			appPart := part(rel) == "brain" || part(rel) == "eval" || part(rel) == "headstore"
			if appPart && !strings.HasPrefix(ip, memPrefix) && strings.HasPrefix(ip, mrModule+"/") {
				continue // app parts (brain, eval, headstore) wire memory to the model runtime: they may import modalities/llm and the other runtime packages of modelrunner
			}
			where := "core/memory/" + rel + " (" + strings.Join(files, ",") + ") imports " + ip
			if !strings.HasPrefix(ip, memPrefix) {
				bad = append(bad, where+": memory must not import anything of modelrunner outside memory (e.g. modalities/llm), nor foreign modules")
				continue
			}
			target := strings.TrimPrefix(ip, memPrefix)
			from, to := part(rel), part(target)
			switch from {
			case "models":
				bad = append(bad, where+": models is a leaf: it imports only the standard library and gpuer/**")
			case "store":
				if to != "models" && to != "store" {
					bad = append(bad, where+": store may import only models, gpuer and the standard library")
				}
			case "core":
				bad = append(bad, where+": the core directory does not exist any more (W2.4: everything is in store)")
			case "filler", "worker", "caller":
				if to != "models" && to != "store" && to != from {
					bad = append(bad, where+": "+from+"/** may import only models, store and itself, never another part")
				}
			}
		}
	}
	sort.Strings(bad)
	for _, b := range bad {
		t.Errorf("forbidden import: %s", b)
	}
}

// TestDepguardLlmDirection: "llm never imports memory" (also for llm tests), except the documented leaf packages of llmMayImport (empty since W1).
func TestDepguardLlmDirection(t *testing.T) {
	root := moduleRoot(t)
	pkgs := scan(t, root)
	llm := pkgs["core/modalities/llm"]
	if llm == nil {
		t.Fatal("core/modalities/llm not found")
	}
	for ip, files := range llm.imports {
		if !strings.HasPrefix(ip, memPrefix) {
			continue
		}
		target := strings.TrimPrefix(ip, memPrefix)
		if _, ok := llmMayImport[target]; !ok {
			t.Errorf("core/modalities/llm (%s) imports memory/%s: not in the known-exception list llmMayImport (llm never imports memory; add a hook instead)", strings.Join(files, ","), target)
		}
	}
	// A stale exception must be removed when the import disappears.
	for target := range llmMayImport {
		if _, ok := llm.imports[memPrefix+target]; !ok {
			t.Errorf("llmMayImport lists memory/%s but modalities/llm no longer imports it: remove the entry", target)
		}
	}
	for target := range splitPending {
		if _, ok := pkgs["core/memory/"+target]; !ok {
			t.Errorf("splitPending lists memory/%s which does not exist any more: remove the entry", target)
		}
	}
}

// leafPackages: the structure-layer prototype (ex core/structure) is an algorithm leaf and must stay free of every other memory package: standard library, gpuer and models only.
var leafPackages = []string{"internal/p2b/layer"}

func TestDepguardLeafPackages(t *testing.T) {
	root := moduleRoot(t)
	pkgs := scan(t, filepath.Join(root, "core/memory"))
	for _, rel := range leafPackages {
		pi := pkgs[rel]
		if pi == nil {
			t.Errorf("leaf package memory/%s not found", rel)
			continue
		}
		for ip, files := range pi.imports {
			if !std(ip) && ip != intconvPk && ip != memPrefix+"models" && !isGpuer(ip) && !onlyTests(files) {
				t.Errorf("core/memory/%s (%s) imports %s: leaf packages import the standard library, intconv, gpuer and models only", rel, strings.Join(files, ","), ip)
			}
		}
	}
}

// TestDepguardCliGone: the memory has no command package of its own; its commands are resources of cmd/cli on the unified API, so memory/cli does
// not exist and nothing imports it.
func TestDepguardCliGone(t *testing.T) {
	root := moduleRoot(t)
	if _, err := os.Stat(filepath.Join(root, "core/memory", "cli")); err == nil {
		t.Errorf("core/memory/cli exists: the memory commands are resources of cmd/cli on the unified API")
	}
	for rel, pi := range scan(t, root) {
		for ip, files := range pi.imports {
			if ip == memPrefix+"cli" {
				t.Errorf("%s (%s) imports memory/cli: the memory commands are resources of cmd/cli", rel, strings.Join(files, ","))
			}
		}
	}
}

// TestDepguardBrainHome: memory/brain (A5) drives modalities/llm and is wired in by exactly two importers, the facade (package modelrunner at the module root)
// and memory/eval (the evaluation frame, W7: it drives the Endless runtime); neither the brain nor eval import a command layer (cmd/...). Nothing else (llm,
// the parts, trainer, the CLI) imports it.
func TestDepguardBrainHome(t *testing.T) {
	root := moduleRoot(t)
	brainPkg := memPrefix + "brain"
	for rel, pi := range scan(t, root) {
		for ip, files := range pi.imports {
			if ip == brainPkg && rel != "." && rel != "core/memory/brain" && rel != "core/memory/eval" {
				t.Errorf("%s (%s) imports memory/brain: only the facade and memory/eval wire the brain in", rel, strings.Join(files, ","))
			}
			if (rel == "core/memory/brain" || rel == "core/memory/eval") && strings.HasPrefix(ip, mrModule+"/cmd/") {
				t.Errorf("%s (%s) imports %s: neither the brain nor the evaluation frame import the command layers", rel, strings.Join(files, ","), ip)
			}
		}
	}
}

// TestDepguardHeadstoreHome: memory/headstore is the persistent store of the memory head and the ONE writer of its places (Sync, called by the miner's graph indexer
// miner/kb/headidx): an app part that drives modalities/llm and gpuer/core/memhead, imports no other memory part, and is imported by memory/brain (the read side of the runtime)
// and by modules outside modelrunner (the miner) only; no command layer.
func TestDepguardHeadstoreHome(t *testing.T) {
	root := moduleRoot(t)
	hsPkg := memPrefix + "headstore"
	for rel, pi := range scan(t, root) {
		for ip, files := range pi.imports {
			// knowledge/headsync is the door through which an application writes the head (it wraps headstore.Sync and the diff) and knowledge/answerer reads the head
			// it decodes with (headstore.Open); both are the plain-data face of headstore for the application layer (plans/three-layer-split.md 2.4 / 2.5). Exactly these two.
			if ip == hsPkg && rel != "core/memory/brain" && rel != "core/memory/headstore" && rel != "core/knowledge/headsync" && rel != "core/knowledge/answerer" {
				t.Errorf("%s (%s) imports memory/headstore: only memory/brain (the read side) and knowledge/headsync + knowledge/answerer (its doors) may, headstore is the one writer of the head", rel, strings.Join(files, ","))
			}
			if rel == "core/memory/headstore" && strings.HasPrefix(ip, memPrefix) && ip != hsPkg {
				t.Errorf("core/memory/headstore (%s) imports %s: it stands beside the memory parts, not on top of them", strings.Join(files, ","), ip)
			}
			if rel == "core/memory/headstore" && strings.HasPrefix(ip, mrModule+"/cmd/") {
				t.Errorf("core/memory/headstore (%s) imports %s: no command layer", strings.Join(files, ","), ip)
			}
		}
	}
	// no second writer of the head's places in modelrunner: Write / FixCentre on a memhead are called by headstore only
	for rel := range scan(t, root) {
		if rel == "core/memory/headstore" {
			continue
		}
		files, _ := filepath.Glob(filepath.Join(root, rel, "*.go"))
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			b, _ := os.ReadFile(f)
			if strings.Contains(string(b), "memhead.New(") {
				t.Errorf("%s creates a memory head: the places of the head are written by memory/headstore only (one path: the miner's graph)", f)
			}
		}
	}
}

// TestDepguardStoreHome: W2.4 merged core/principals, core/store, core/structure, filler/emergent, filler/segment and filler/ingest into memory/store. None of those
// directories (and no core directory at all) may exist any more, and store holds exactly one package.
func TestDepguardStoreHome(t *testing.T) {
	root := moduleRoot(t)
	for _, gone := range []string{"core/memory/core", "core/memory/filler/emergent", "core/memory/filler/segment", "core/memory/filler/ingest"} {
		if _, err := os.Stat(filepath.Join(root, gone)); err == nil {
			t.Errorf("%s exists: since W2.4 it lives in memory/store (or memory/internal/p2b/layer)", gone)
		}
	}
	fset := token.NewFileSet()
	m, _ := filepath.Glob(filepath.Join(root, "core/memory/store", "*.go"))
	if len(m) == 0 {
		t.Fatal("core/memory/store not found")
	}
	for _, p := range m {
		f, err := parser.ParseFile(fset, p, nil, parser.PackageClauseOnly)
		if err != nil {
			t.Fatal(err)
		}
		if f.Name.Name != "store" {
			t.Errorf("%s is package %s: memory/store holds exactly the package store", p, f.Name.Name)
		}
	}
}

// TestDepguardModelsHome: the value types moved to memory/models in W2.2 must not be declared again in the packages they came from (a copy there would hide a
// missing import and let two types of the same name drift apart).
func TestDepguardModelsHome(t *testing.T) {
	root := moduleRoot(t)
	moved := map[string][]string{
		"core/memory/store": {"type Kind ", "type Principal ", "type PrincipalKind ", "type MemberRole ", "type Member ", "type PrincipalInfo ", "type AuditEntry ", "type Quota ",
			"type Ref ", "type ProvRec ", "type UnitProv ", "type SourceMeta ", "type RollbackSpec ", "type RollbackPlan ", "type RollbackStage ", "type Result ", "type LexHit ", "type LexHits ", "type Stats ",
			"type CompactStats ", "type ForgetSink ", "type Document ", "type WeaveFunc ", "type IngestStats ", "type PromotionRequest ", "type PromotionBlock ", "type ReattrUnit ", "type ReattrEvent ",
			"type Entry ", "type Unit ", "type SegConfig ", "type Span ", "type Hit ", "type Node ", "type HierConfig ", "type MapEntry ", "type BlockHit ", "type SummaryRec "},
	}
	for dir, names := range moved {
		err := filepath.WalkDir(filepath.Join(root, dir), func(p string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(p, ".go") {
				return err
			}
			b, rerr := os.ReadFile(p)
			if rerr != nil {
				return rerr
			}
			for _, n := range names {
				if strings.Contains(string(b), "\n"+n) {
					t.Errorf("%s declares %q again: it lives in memory/models since W2.2", p, strings.TrimSpace(n))
				}
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

// TestDepguardFillerCallerHome: W5.1/W5.2 cut the write side (filler) and the read side (caller) out of brain and store. Each is ONE package of its directory, it
// imports only the standard library, gpuer, models and store (the generic rule of TestDepguardMemoryBoundaries: never the other part, never worker, brain,
// cli or the model runtime), and the functions that moved there are not declared again in store.
func TestDepguardFillerCallerHome(t *testing.T) {
	root := moduleRoot(t)
	fset := token.NewFileSet()
	for _, part := range []string{"filler", "caller"} {
		m, _ := filepath.Glob(filepath.Join(root, "core/memory", part, "*.go"))
		if len(m) == 0 {
			t.Errorf("core/memory/%s not found", part)
			continue
		}
		for _, p := range m {
			f, err := parser.ParseFile(fset, p, nil, parser.PackageClauseOnly)
			if err != nil {
				t.Fatal(err)
			}
			if f.Name.Name != part {
				t.Errorf("%s is package %s: memory/%s holds exactly the package %s", p, f.Name.Name, part, part)
			}
		}
	}
	// the bulk ingest lives in filler since W5.1; the draft index, the retrieval fusion and the excerpt window live in caller since W5.2
	moved := map[string][]string{
		"core/memory/store": {"func Documents(", "func DocumentsBy(", "func Into(", "func IngestGlobal(", "func FuseRRF(", "func BestWindow("},
	}
	for dir, names := range moved {
		err := filepath.WalkDir(filepath.Join(root, dir), func(p string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
				return err
			}
			b, rerr := os.ReadFile(p)
			if rerr != nil {
				return rerr
			}
			for _, n := range names {
				if strings.Contains(string(b), "\n"+n) {
					t.Errorf("%s declares %q again: it lives in memory/filler or memory/caller since W5", p, n)
				}
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	// brain does not keep copies of what the parts own
	var keep = []string{"func bestWindow(", "func idfWeights(", "func fuseRRF(", "func textBlock(", "func (e *Endless) mergeCandidates(", "func (e *Endless) userTarget(", "func brainUserTenant("}
	files, _ := filepath.Glob(filepath.Join(root, "core/memory/brain", "*.go"))
	for _, p := range files {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range keep {
			if strings.Contains(string(b), "\n"+n) {
				t.Errorf("%s declares %q again: it lives in memory/filler or memory/caller since W5", p, n)
			}
		}
	}
}

// TestDepguardWorkerHome: W5.3/W5.4 merged worker/consolidate and worker/monitor into the ONE package memory/worker (background and maintenance work on the store), moved the
// synthetic world to memory/internal/synth (archived in W8) and thinned the brain to the turn loop plus the implementations of the model interfaces.
func TestDepguardWorkerHome(t *testing.T) {
	root := moduleRoot(t)
	for _, gone := range []string{"core/memory/worker/consolidate", "core/memory/worker/monitor"} {
		if _, err := os.Stat(filepath.Join(root, gone)); err == nil {
			t.Errorf("%s exists: since W5.3 it lives in memory/worker (the synthetic world was archived in W8)", gone)
		}
	}
	fset := token.NewFileSet()
	for _, tc := range []struct{ dir, pkg string }{{"core/memory/worker", "worker"}} {
		m, _ := filepath.Glob(filepath.Join(root, tc.dir, "*.go"))
		if len(m) == 0 {
			t.Errorf("%s not found", tc.dir)
		}
		for _, p := range m {
			f, err := parser.ParseFile(fset, p, nil, parser.PackageClauseOnly)
			if err != nil {
				t.Fatal(err)
			}
			if f.Name.Name != tc.pkg {
				t.Errorf("%s is package %s: %s holds exactly the package %s", p, f.Name.Name, tc.dir, tc.pkg)
			}
		}
	}
	// the production worker does not declare the synthetic world
	synthetic := []string{"type Gen ", "type Example ", "type Schema ", "type Presentation ", "func NewGen(", "func ReaderMix(", "func SyntheticKnowledge("}
	// the brain does not keep copies of what the worker owns
	owned := []string{"type AdapterRegistry ", "type LearnWorker ", "type LearnState ", "type Cycle ", "type TracePool ", "type TaskSet ", "type exchange ", "func PrincipalUnits(", "func RollbackStages(", "func PrincipalAdapterRegistry(",
		"type endlessSummarizer ", "func cleanGenerated(", "func ReplayGolden(", "func ReplayAnswer("}
	check := func(dir string, names []string, why string) {
		files, _ := filepath.Glob(filepath.Join(root, dir, "*.go"))
		for _, p := range files {
			b, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			for _, n := range names {
				if strings.Contains(string(b), "\n"+n) {
					t.Errorf("%s declares %q: %s", p, strings.TrimSpace(n), why)
				}
			}
		}
	}
	check("core/memory/worker", synthetic, "the worker is the production side; there is no synthetic world in the tree")
	if _, err := os.Stat(filepath.Join(root, "core/memory/internal/synth")); err == nil {
		t.Errorf("core/memory/internal/synth exists: the synthetic world was archived in W8 (_quarantine/archived-V2/W8)")
	}
	check("core/memory/brain", owned, "it lives in memory/worker since W5.3")
	// the brain stays thin: the turn loop and the wiring (production lines; tests and the model-bound learning side learn_model.go excluded)
	n := 0
	files, _ := filepath.Glob(filepath.Join(root, "core/memory/brain", "*.go"))
	for _, p := range files {
		if strings.HasSuffix(p, "_test.go") || filepath.Base(p) == "learn_model.go" { // learn_model.go is the model-bound half of the learning cycle (trainer process, runner): the Trainer implementation lives in the brain by design
			continue
		}
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		n += strings.Count(string(b), "\n")
	}
	if n > 1500 {
		t.Errorf("core/memory/brain has %d production lines: it is the turn loop plus the model-interface implementations (limit 1500); put the rest in filler, caller or worker", n)
	}
}

// TestDepguardLearningHasNoSyntheticSource: since W6 (P5b) the learning loop learns from REAL data only (the outcome log, the principal's units, the
// golden log). There is no synthetic world in the tree (core/memory/internal/synth was archived in W8), no production file imports one, and the pieces of the old
// loop (Hebbian feedback, node consolidation on synthetic data, the synthetically trained reader adapter, the suite/verdict gate) are gone.
func TestDepguardLearningHasNoSyntheticSource(t *testing.T) {
	root := moduleRoot(t)
	fset := token.NewFileSet()
	for _, part := range []string{"brain", "worker", "caller", "filler", "store", "models", "eval", "headstore"} {
		_ = filepath.WalkDir(filepath.Join(root, "core/memory", part), func(p string, d os.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
				return nil
			}
			f, perr := parser.ParseFile(fset, p, nil, parser.ImportsOnly)
			if perr != nil {
				t.Fatal(perr)
			}
			for _, im := range f.Imports {
				if strings.HasSuffix(strings.Trim(im.Path.Value, `"`), "core/memory/internal/synth") {
					t.Errorf("%s imports memory/internal/synth: the synthetic world is test tooling, never a source of production learning", p)
				}
			}
			return nil
		})
	}
	for _, gone := range []string{"core/memory/worker/consolidate.go", "core/memory/worker/gate.go", "core/memory/worker/sleep.go", "core/memory/store/memory_outcomes.go"} {
		if _, err := os.Stat(filepath.Join(root, gone)); err == nil {
			t.Errorf("%s exists: it belonged to the learning loop that W6 replaced", gone)
		}
	}
	// the Hebbian feedback and the usage/learned side files are not declared any more
	for dir, names := range map[string][]string{
		"core/memory/store":  {"func (mt *Maintenance) Learn(", "func (mt *Maintenance) LearnUseful(", "func (m *Structure) Feedback(", "type LearnRec ", "type UsageRec "},
		"core/memory/worker": {"type ConsolidationWorker ", "type SelectPolicy ", "type Suite ", "type GateVerdict "},
	} {
		files, _ := filepath.Glob(filepath.Join(root, dir, "*.go"))
		for _, p := range files {
			if strings.HasSuffix(p, "_test.go") {
				continue
			}
			b, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			for _, n := range names {
				if strings.Contains(string(b), "\n"+n) {
					t.Errorf("%s declares %q: removed in W6", p, strings.TrimSpace(n))
				}
			}
		}
	}
}

// TestDepguardEvalFrame: since W7 the evaluation is ONE package (core/memory/eval, no sub packages: accept, diary and evalx were merged into it, the endless-eval suites of
// the old command package and the openbench program became its suites); the facade's EvaluateMemory runs them.
func TestDepguardEvalFrame(t *testing.T) {
	root := moduleRoot(t)
	entries, err := os.ReadDir(filepath.Join(root, "core/memory", "eval"))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if e.IsDir() {
			t.Errorf("core/memory/eval/%s: the evaluation frame is one package without sub packages (W7)", e.Name())
		}
	}
	for _, gone := range []string{"core/memory/internal/cmd/openbench"} {
		if _, err := os.Stat(filepath.Join(root, gone)); err == nil {
			t.Errorf("%s exists: W7 replaced it with the suites of memory/eval", gone)
		}
	}
	// the suite files are the only place that names the suites; every suite is registered in runner.go
	b, err := os.ReadFile(filepath.Join(root, "core/memory", "eval", "runner.go"))
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"scaleSuite", "recallSuite", "overviewSuite", "toolsSuite", "learnSuite", "specSuite", "fluencySuite"} {
		if !strings.Contains(string(b), s+"{}") {
			t.Errorf("core/memory/eval/runner.go does not register %s", s)
		}
	}
}
