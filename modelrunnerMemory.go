package modelrunner

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"

	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/memory/brain"
	"github.com/siherrmann/modelrunner/core/memory/eval"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/model"
)

// llmRunner is a loaded language model whose runner the memory drives: the
// turns of a memory completion, the tokenizer of the stored units, the
// checkpoint the learning cycle trains on.
type llmRunner interface {
	// LLM waits for the model's turn and returns its runner with the function
	// that hands the turn back, so a memory call and a completion never share
	// the device buffers of the model.
	LLM(ctx context.Context) (*llm.ModelRunner, func(), error)
}

// memoryContextLength is the per-sequence context of the models the memory
// loads itself to measure adapter stacks.
const memoryContextLength = 4096

// sysAdmin is the actor of the administrative calls of the API: the system
// administrator, who may manage every principal.
var sysAdmin = models.Principal{Roles: []string{models.RoleAdmin}}

// memory is the endless memory of a ModelRunner (Options.MemoryDir), opened
// on first use. A directory has one handle per process: the offline admin
// until a completion with a user needs the turn runtime, then the Endless on
// that completion's model, which owns the directory from then on. mu guards
// the handle; a turn, a learning cycle or a monitor run works outside it,
// counted in calls, so the handle is only replaced while no call works on it.
type memory struct {
	dir string

	mu     sync.Mutex
	admin  *brain.EndlessAdmin
	end    *brain.Endless
	runner *llm.ModelRunner // the runner end is open on
	calls  int              // calls working on the handle outside mu
}

// memory returns the memory of mr, created on the first call. Without
// Options.MemoryDir it is ErrInvalid.
func (mr *ModelRunner) memory() (*memory, error) {
	if mr.o.MemoryDir == "" {
		return nil, fmt.Errorf("%w: the memory needs Options.MemoryDir", model.ErrInvalid)
	}
	mr.mu.Lock()
	defer mr.mu.Unlock()
	if mr.closed {
		return nil, fmt.Errorf("memory: the model runner is closed")
	}
	if mr.mem == nil {
		mr.mem = &memory{dir: mr.o.MemoryDir}
	}
	m, ok := mr.mem.(*memory)
	if !ok {
		return nil, fmt.Errorf("memory: %T is no endless memory", mr.mem)
	}
	return m, nil
}

// Close closes the handle of the directory and the outcome logs opened on it.
func (m *memory) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	err := m.closeHandle()
	store.CloseOutcomeLogs(m.dir)
	return err
}

// closeHandle closes the open handle, if any; the caller holds mu.
func (m *memory) closeHandle() error {
	var err error
	if m.end != nil {
		err = m.end.Close()
		m.end, m.runner = nil, nil
	}
	if m.admin != nil {
		err = errors.Join(err, m.admin.Close())
		m.admin = nil
	}
	return err
}

// manager is the scope manager of the open handle, opening the offline admin
// when none is open; the caller holds mu. A directory that holds no memory
// yet is ErrNotFound: the first completion with a user creates it, with the
// tokenizer of its model.
func (m *memory) manager() (*store.Manager, error) {
	if m.end != nil {
		return m.end.Manager(), nil
	}
	if m.admin == nil {
		if _, err := os.Stat(filepath.Join(m.dir, models.FormatFile)); errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("memory %s holds no store yet (a completion with a user creates it): %w", m.dir, model.ErrNotFound)
		}
		a, err := brain.OpenEndlessAdmin(m.dir)
		if err != nil {
			return nil, fmt.Errorf("open memory %s: %w", m.dir, err)
		}
		m.admin = a
	}
	return m.admin.Manager(), nil
}

// do runs f on the scope manager under mu: the administrative calls are file
// operations of the store, never a device call.
func (m *memory) do(f func(mgr *store.Manager) error) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	mgr, err := m.manager()
	if err != nil {
		return err
	}
	return f(mgr)
}

// hold returns the scope manager with a call counted on the handle, and the
// function that ends the call: a long call (a learning cycle, a monitor run)
// works on the store outside mu without the handle being replaced under it.
func (m *memory) hold() (*store.Manager, func(), error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	mgr, err := m.manager()
	if err != nil {
		return nil, nil, err
	}
	m.calls++
	return mgr, m.release, nil
}

// release ends a call of hold or endless.
func (m *memory) release() {
	m.mu.Lock()
	m.calls--
	m.mu.Unlock()
}

// endless returns the Endless on runner with a call counted on it, and the
// function that ends the call. The memory switches to runner when it is open
// on another one (or as the offline admin) and no call works on the handle;
// otherwise the call is refused.
func (m *memory) endless(runner *llm.ModelRunner) (*brain.Endless, func(), error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.end == nil || m.runner != runner {
		if m.calls > 0 {
			return nil, nil, fmt.Errorf("%w: the memory is busy with a call on another model", model.ErrInvalid)
		}
		if err := m.closeHandle(); err != nil {
			return nil, nil, fmt.Errorf("memory: %w", err)
		}
		if err := os.MkdirAll(m.dir, 0o750); err != nil {
			return nil, nil, fmt.Errorf("memory: %w", err)
		}
		e, err := brain.DefaultTurnOptions().Open(runner, m.dir)
		if err != nil {
			return nil, nil, fmt.Errorf("open memory %s: %w", m.dir, err)
		}
		// A model loaded with an adapter branch runs the turns with the
		// adapters of the principals the turn acts as.
		if runner.LoRARank() > 0 {
			slots, err := llm.NewAdapterSlots(runner)
			if err != nil {
				return nil, nil, errors.Join(fmt.Errorf("memory: %w", err), e.Close())
			}
			e.AttachAdapters(slots, m.registry(e.Manager()))
		}
		m.end, m.runner = e, runner
	}
	m.calls++
	return m.end, m.release, nil
}

// registry is the adapter registry of the memory: the principal adapters live
// in the principals' state directories, so they go with the principal.
func (m *memory) registry(mgr *store.Manager) *worker.AdapterRegistry {
	return worker.PrincipalAdapterRegistry(filepath.Join(m.dir, "adapters"), mgr)
}

// memoryError is err of the memory packages with the error of the API it
// means wrapped in front: a principal or scope that is not there is
// ErrNotFound, one that is there already ErrExists, an invalid id or the
// last admin of a group ErrInvalid.
func memoryError(err error) error {
	switch {
	case err == nil:
		return nil
	case errors.Is(err, models.ErrNoPrincipal), errors.Is(err, models.ErrNoScope):
		return fmt.Errorf("%w: %w", model.ErrNotFound, err)
	case errors.Is(err, models.ErrExists):
		return fmt.Errorf("%w: %w", model.ErrExists, err)
	case errors.Is(err, models.ErrBadID), errors.Is(err, models.ErrLastAdmin):
		return fmt.Errorf("%w: %w", model.ErrInvalid, err)
	}
	return err
}

// principalMemory is the memory of the principal pid as the outcome log and
// the monitors read it: its state directory and its scope, no structure
// index. A principal that is not there is models.ErrNoPrincipal.
func (m *memory) principalMemory(mgr *store.Manager, pid string) (*store.Memory, error) {
	pid = store.NormPrincipal(pid)
	kind, name, err := store.SplitPrincipal(pid)
	if err != nil {
		return nil, err
	}
	if _, err := mgr.GetPrincipal(pid); err != nil {
		return nil, err
	}
	pd, err := mgr.PrincipalDir(pid)
	if err != nil {
		return nil, err
	}
	pm := &store.Memory{PID: pid, Kind: models.Group, Dir: pd}
	if kind == models.KindPerson {
		pm.Kind, pm.Dir = models.User, store.UserStateDir(m.dir, name)
	}
	if pm.Scope, err = mgr.PrincipalScope(pid); err != nil {
		return nil, err
	}
	return pm, nil
}

// languageModel is the runner and the checkpoint path of the loaded completion
// model id the memory's learning and measuring run on, with a call counted on
// it and its turn taken, and the function that ends the call.
func (mr *ModelRunner) languageModel(ctx context.Context, id string) (*llm.ModelRunner, string, func(), error) {
	if id == "" {
		return nil, "", nil, fmt.Errorf("%w: the call needs the id of a loaded completion model", model.ErrInvalid)
	}
	e, done, err := engineOf[llmRunner](mr, id)
	if err != nil {
		return nil, "", nil, err
	}
	mr.mu.Lock()
	path := mr.models[id].m.Path
	mr.mu.Unlock()
	r, give, err := e.LLM(ctx)
	if err != nil {
		done()
		return nil, "", nil, err
	}
	return r, path, func() { give(); done() }, nil
}

// memoryRunnerOptions are the load options of a model the memory loads itself
// beside the loaded one (the stacks the monitors measure, the second model of
// the fluency suite), with an adapter branch of rank (0: none): the device
// options of mr, one prefix-cached sequence of memoryContextLength tokens.
func (mr *ModelRunner) memoryRunnerOptions(rank int, targets []string, minLayer int) llm.RunnerOptions {
	return llm.RunnerOptions{
		Platform: mr.o.Platform, GPULimitMB: mr.o.GPULimitMB, Verbose: mr.o.Verbose,
		OffloadStorage: mr.o.Offload, QoS: mr.o.QoS, KVOffloadDisk: mr.o.KVOffloadDisk,
		KVCacheSeqs: 1, ContextLength: memoryContextLength,
		LoRARank: rank, LoRATargets: targets, LoRAMinLayer: minLayer,
	}
}

// createMemoryCompletion runs a CompletionSet with a User through the endless
// memory of that user: every item is one turn of the user's one conversation,
// in their order, with the global scope and the user's whole history searched
// before it. emit gets the text as it comes.
func (mr *ModelRunner) createMemoryCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) (*model.CompletionSet, error) {
	if err := model.Validate(c, model.TAG_CREATE); err != nil {
		return nil, err
	}
	if c.User == "" {
		return nil, fmt.Errorf("%w: a memory completion needs a user", model.ErrInvalid)
	}
	for i, it := range c.Items {
		if len(it.Images) > 0 || it.Audio != "" {
			return nil, fmt.Errorf("%w: item %d: the memory reads text only", model.ErrInvalid, i)
		}
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	runner, _, done, err := mr.languageModel(ctx, c.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	e, end, err := m.endless(runner)
	if err != nil {
		return nil, err
	}
	defer end()
	if slices.Contains(c.Speculative, "brain") {
		if err := e.EnableDrafting(); err != nil {
			return nil, fmt.Errorf("memory completion: %w", err)
		}
	}

	out := *c
	out.Items = slices.Clone(c.Items)
	out.Stats = model.CompletionStats{}
	for i := range out.Items {
		it := &out.Items[i]
		o := brain.ChatOptions{MaxTokens: it.MaxTokens, System: c.System, Speculative: c.Speculative, DraftTokens: c.DraftTokens}
		if o.MaxTokens <= 0 {
			o.MaxTokens = c.MaxTokens
		}
		if o.MaxTokens <= 0 {
			o.MaxTokens = 128
		}
		if s := it.Sampling; s != nil {
			o.Sampling = memorySampling(s)
		} else if c.Sampling != nil {
			o.Sampling = memorySampling(c.Sampling)
		}
		if emit != nil {
			item := i
			o.OnToken = func(piece string) { emit(model.Token{Item: item, Text: piece}) }
		}
		r, err := e.Chat(ctx, c.User, it.Prompt, o)
		if err != nil {
			return nil, fmt.Errorf("memory completion of %q, item %d: %w", c.User, i, err)
		}
		it.Text = r.Answer
		out.Stats.PromptTokens += r.Prompt
		out.Stats.CachedTokens += r.Cached
		out.Stats.OutputTokens += r.Stats.DecodeTokens
		out.Stats.Prefill += r.Stats.PrefillDur
		out.Stats.Decode += r.Stats.DecodeDur
	}
	return &out, nil
}

// memorySampling is the sampling configuration of the engine for s.
func memorySampling(s *model.Sampling) *text.SamplingConfig {
	return &text.SamplingConfig{
		Temperature: s.Temperature, TopK: s.TopK, TopP: s.TopP, MinP: s.MinP,
		RepetitionPenalty: s.RepetitionPenalty, FrequencyPenalty: s.FrequencyPenalty, PresencePenalty: s.PresencePenalty, Seed: s.Seed,
	}
}

// EvaluateMemory runs one suite of the evaluation frame of the memory
// (memory/eval) with its default parameters on fresh memory directories below
// the system temp directory, on the loaded completion model e.Model ("": the
// suites that need a model are skipped). The real material comes from the
// modelrunner repository the working directory is in (eval.RepoRoot) and its
// sibling projects. A failing suite is a result, not an
// error: Verdict says it.
func (mr *ModelRunner) EvaluateMemory(ctx context.Context, e *model.MemoryEvaluation) (*model.MemoryEvaluation, error) {
	if err := model.Validate(e, model.TAG_CREATE); err != nil {
		return nil, err
	}
	suites, err := eval.Select(e.Mode)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", model.ErrInvalid, err)
	}
	var out bytes.Buffer
	env := eval.NewEnv(&out)
	wd, err := os.Getwd()
	if err != nil {
		return nil, fmt.Errorf("evaluate memory: %w", err)
	}
	if env.Opts.Root, err = eval.RepoRoot(wd); err != nil {
		return nil, fmt.Errorf("evaluate memory: %w", err)
	}
	if e.Model != "" {
		runner, path, done, err := mr.languageModel(ctx, e.Model)
		if err != nil {
			return nil, err
		}
		defer done()
		// The loaded model is the model of the run; the fluency suite loads
		// its second model itself. env.Close is not called: it would close
		// the loaded model.
		env.Model = path
		env.Load = func(p string, slots int) (*llm.ModelRunner, error) {
			if p == path {
				return runner, nil
			}
			o := mr.memoryRunnerOptions(0, nil, 0)
			o.ContextLength = slots
			return llm.NewModelRunner(p, o)
		}
	}
	rep := eval.Run(ctx, env, suites)
	res := *e
	res.Verdict = string(rep.Verdict)
	res.Report = out.String() + rep.Summary()
	return &res, nil
}
