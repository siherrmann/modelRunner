package modelmanager

import (
	"context"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/model"
)

// parkedBudgetBytes bounds the host RAM all parked prefix caches may hold
// together; beyond it the least valuable (fewest cached tokens) are dropped.
const parkedBudgetBytes = 8 << 30

// Options are the host hooks and overrides of a Manager. All fields are
// optional.
type Options struct {
	// Loader loads one model at its floor. Default: LoadModelAtFloor with
	// PackedCacheDir. Inject a fake to run without a GPU.
	Loader Loader
	// PackedCacheDir is where packed cold weights are kept between loads.
	// Default: DefaultPackedCacheDir(). Only used by the default Loader.
	PackedCacheDir string

	// Gate is taken for the whole of a switch: the host waits there for its
	// in-flight generations and holds new ones back. ok=false means a switch (or
	// anything else exclusive) is already in progress and the switch is refused;
	// release is called when the switch ends. Default: no gating.
	Gate func() (release func(), ok bool)

	// Prepare runs right after a model was loaded, before it becomes active. The
	// host builds what it needs on top of lm.Pipe (scheduler, chat template),
	// stores it in lm.Host and runs goroutines under lm.Context(). An error fails
	// the load: the model is closed and the previous one is brought back.
	Prepare func(lm *LoadedModel) error

	// OnActivate is called when a model became the active one, after Prepare and
	// after the arena was sized, and before the background promotion starts: the
	// host swaps its scheduler+template pair here. old is the model that was
	// active before (already unloaded and closed -- use it only to identify what
	// to drop), nil for the first activation. It is also called when a failed
	// switch restores the previous model.
	OnActivate func(old, new *LoadedModel)

	// SmallModels, when set, names the other models that share the device with the decoding model (an embedder, an entity model) and the footprint of each. The VRAM rule
	// (llm.PlanVRAM) reserves them completely and first and sizes the weight arena of the decoding model from what is left; it is asked at every switch, so a small model
	// that has been loaded since is no longer reserved a second time (VRAMSmall.Loaded). Nil: no small models.
	SmallModels func() []llm.VRAMSmall
	// VRAMSafetyMB is the slice of free VRAM the rule never uses (0 = llm.VRAMSafetyBytes).
	VRAMSafetyMB int

	// Logf receives the progress lines ("[Switch] ..."). Default: fmt.Printf.
	Logf func(format string, args ...any)
}

// Manager keeps a catalogue of models and has at most one of them loaded. A
// switch waits (through Options.Gate) for in-flight generations, unloads the
// previous model entirely, loads the new one at its minimal floor and hands it
// to the host (Options.OnActivate). Generation can then start immediately over
// the new model streaming path while it is promoted to full residency in the
// background.
//
// The previous model must be unloaded FIRST, not after: two loaded models do
// not fit on the card together (see LoadedModel), and the load of the new one
// would otherwise land in paged memory. The cost is the load itself, measured
// at about 1 s (Bonsai) to 3 s (Gemma, Qwen) for the floor, plus the promotion
// that follows.
type Manager struct {
	ctx  context.Context
	opts Options

	models    map[string]model.Model
	order     []string
	defaultID string

	// arena backs the active model weights beyond its floor. It is sized from
	// the VRAM actually free once that model floor is loaded (see sizeArenaFor),
	// so a model bigger than the card allows is promoted only as far as fits and
	// streams the rest, rather than spilling.
	arena *llm.SharedWeightArena

	mu sync.Mutex // guards loaded/active/switchingID/lastErr/lastErrID/parked -- NOT held across a load

	// parked holds, per model id, the prefix cache of a model that was switched
	// away from (host RAM), restored when that model is loaded again.
	parked map[string]*llm.ParkedKV
	loaded map[string]*LoadedModel
	active model.Model // zero value until the first successful ActivateModel

	// switchingID is the id an ActivateModel call is currently loading, or ""
	// when no switch is in flight: ListModel marks it Loading, so a UI can poll
	// it instead of blocking a request on ActivateModel itself.
	switchingID string
	// lastErr is the most recently finished ActivateModel call error (nil on
	// success), cleared the moment a new attempt actually starts; lastErrID is
	// the model it was about ("" if it named none).
	lastErr   error
	lastErrID string

	// seq is bumped by every ActivateModel call and read back by its background
	// promotion (see promote) to detect that a later call has already superseded
	// it, so a rapid double-switch does not promote a target the user has already
	// switched away from again.
	seq atomic.Int64
}

// NewManager validates cfg and returns a manager with no active model yet --
// callers must ActivateModel the intended initial one (DefaultModelID) before
// serving any generation. ctx bounds the lifetime of every loaded model.
func NewManager(ctx context.Context, cfg Config, opts Options) (*Manager, error) {
	models, order, defaultID, err := buildModels(cfg)
	if err != nil {
		return nil, err
	}
	m := &Manager{
		ctx: ctx, opts: opts,
		models: models, order: order, defaultID: defaultID,
		arena:  llm.NewSharedWeightArena(),
		loaded: make(map[string]*LoadedModel),
		parked: make(map[string]*llm.ParkedKV),
	}
	if m.opts.Logf == nil {
		m.opts.Logf = func(format string, args ...any) { fmt.Fprintf(os.Stderr, format, args...) }
	}
	if m.opts.Loader == nil {
		dir := opts.PackedCacheDir
		if dir == "" {
			dir = DefaultPackedCacheDir()
		}
		m.opts.Loader = func(ctx context.Context, p model.Model, arena *llm.SharedWeightArena, parked *llm.ParkedKV) (*LoadedModel, error) {
			return LoadModelAtFloor(ctx, p, arena, parked, dir)
		}
	}
	return m, nil
}

// DefaultModelID is the configured default model id (the first model when the
// config named none or an unknown one).
func (m *Manager) DefaultModelID() string { return m.defaultID }

// GetModel returns the model id of the catalogue with its status.
func (m *Manager) GetModel(ctx context.Context, id string) (*model.Model, error) {
	p, ok := m.models[id]
	if !ok {
		return nil, fmt.Errorf("model %q: %w", id, model.ErrNotFound)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	out := m.status(p)
	return &out, nil
}

// ActiveID is the id of the loaded, serving model, "" before the first
// successful ActivateModel.
func (m *Manager) ActiveID() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.active.ID
}

// Close unloads every loaded model; it is safe to call more than once.
func (m *Manager) Close() {
	m.mu.Lock()
	loaded := m.loaded
	m.loaded = nil
	m.mu.Unlock()
	for _, lm := range loaded {
		lm.Close()
	}
}

// ListModel lists the models of the catalogue in display order with their
// status: the active one, the one being loaded, the error of the last attempt.
func (m *Manager) ListModel(ctx context.Context, filter model.ModelFilter) ([]model.Model, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]model.Model, 0, len(m.order))
	for _, id := range m.order {
		p := m.status(m.models[id])
		if (filter.Kind != "" && p.Kind != filter.Kind) || (filter.Active && !p.Active) {
			continue
		}
		out = append(out, p)
	}
	return out, nil
}

// status is p with its status filled in. The caller holds m.mu.
func (m *Manager) status(p model.Model) model.Model {
	p.Active = p.ID == m.active.ID
	p.Loading = p.ID == m.switchingID
	if m.lastErrID == p.ID && m.lastErr != nil {
		p.Err = m.lastErr.Error()
	}
	return p
}

// ActivateModel makes model id the active one: it takes the Gate, unloads the
// previous model, loads the new one at its minimal floor, runs the Prepare hook
// and calls OnActivate. It returns nil at once if id is already active. A load
// failure leaves the previous model active again if it can be brought back.
// The lifetime of the loaded model is the Manager context, not ctx; ctx only
// lets a caller that is already cancelled skip the switch.
func (m *Manager) ActivateModel(ctx context.Context, id string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	p, ok := m.models[id]
	if !ok {
		err := fmt.Errorf("unknown model %q: %w", id, model.ErrNotFound)
		m.setLastErr("", err)
		return err
	}

	m.mu.Lock()
	if p.ID == m.active.ID {
		m.mu.Unlock()
		return nil
	}
	m.mu.Unlock()

	if m.opts.Gate != nil {
		release, ok := m.opts.Gate()
		if !ok {
			err := fmt.Errorf("a model switch is already in progress -- try again in a moment")
			m.setLastErr(p.ID, err)
			return err
		}
		defer release()
	}

	m.mu.Lock()
	m.switchingID = p.ID
	m.lastErr, m.lastErrID = nil, ""
	prevProfile := m.active
	prev := m.loaded[prevProfile.ID]
	m.mu.Unlock()
	mySeq := m.seq.Add(1)

	finish := func(lm *LoadedModel, profile model.Model, err error) error {
		m.mu.Lock()
		if lm != nil {
			m.loaded[profile.ID] = lm
			m.active = profile
		}
		m.switchingID = ""
		m.lastErr = err
		m.lastErrID = ""
		if err != nil {
			m.lastErrID = profile.ID
		}
		m.mu.Unlock()
		return err
	}

	if prev != nil {
		start := time.Now()
		m.park(prevProfile.ID, prev)
		prev.stopPromote() // before the arena goes: the climb writes into it
		if prev.Pipe != nil {
			m.arena.Discard(prev.Pipe, prev.Pipe.Gpuer.Driver)
		}
		prev.Close()
		m.mu.Lock()
		delete(m.loaded, prevProfile.ID)
		m.active = model.Model{}
		m.mu.Unlock()
		m.opts.Logf("[Switch] unloaded %s in %.1fs\n", prevProfile.ID, time.Since(start).Seconds())
	}

	start := time.Now()
	lm, err := m.load(p)
	if err != nil {
		// Do not leave the host without a model: try to bring the previous one back.
		if prev != nil {
			if back, backErr := m.load(prevProfile); backErr == nil {
				m.sizeArenaFor(back)
				m.activate(prev, back)
				_ = finish(back, prevProfile, nil)
				m.startPromote(mySeq, back)
			}
		}
		return finish(nil, p, err)
	}
	m.opts.Logf("[Switch] loaded %s at its floor in %.1fs\n", p.ID, time.Since(start).Seconds())

	m.sizeArenaFor(lm)
	m.activate(prev, lm)
	_ = finish(lm, p, nil)
	m.startPromote(mySeq, lm)
	return nil
}

// load runs the Loader for p and then the Prepare hook; a failing Prepare
// closes the model again.
func (m *Manager) load(p model.Model) (*LoadedModel, error) {
	lm, err := m.opts.Loader(m.ctx, p, m.arena, m.takeParked(p.ID))
	if err != nil {
		return nil, err
	}
	if m.opts.Prepare != nil {
		if err := m.opts.Prepare(lm); err != nil {
			lm.Close()
			return nil, fmt.Errorf("%s: %w", p.Name, err)
		}
	}
	return lm, nil
}

// activate hands lm to the host.
func (m *Manager) activate(old, lm *LoadedModel) {
	if m.opts.OnActivate != nil {
		m.opts.OnActivate(old, lm)
	}
}

// sizeArenaFor sizes the weight arena by the VRAM rule (llm.PlanVRAM) now that lm floor is loaded: the free memory (plus the floor, which is the model's own) less the safety
// slice, less the small models that are not loaded yet (Options.SmallModels, reserved completely and first), less the KV pool and the scratch of this model. The remaining
// layers promote only as far as that reaches; a model that fits (Bonsai, Gemma on a 16 GB card) becomes fully resident, a bigger one (Qwen) keeps its tail on the cold,
// streamed path -- automatically, and so that the driver is never asked for memory the card does not have.
func (m *Manager) sizeArenaFor(lm *LoadedModel) {
	if lm.Pipe == nil {
		return
	}
	runner := lm.Pipe
	mi, ok := runner.Gpuer.Driver.(backend.MemoryInfoer)
	if !ok {
		return
	}
	free, total := mi.FreeMemory()
	layers := runner.Layouts()
	perLayer := make([]int64, len(layers))
	for i, l := range layers {
		perLayer[i] = l.TotalBytes
	}
	floorBytes := runner.ResidencePlan().ResidentBytes
	var small []llm.VRAMSmall
	if m.opts.SmallModels != nil {
		small = m.opts.SmallModels()
	}
	kv := lm.KVBudgetBytes // the ceiling; the pool the model allocates is what the plan has to reserve
	if pool := runner.KVPoolBytes(lm.MaxBatch); pool > 0 && pool < kv {
		kv = pool
	}
	plan, err := llm.PlanVRAM(llm.VRAMInput{
		FreeBytes: free, TotalBytes: total, SafetyBytes: int64(m.opts.VRAMSafetyMB) << 20, Small: small,
		LayerBytes: perLayer, ResidentBytes: floorBytes, FixedBytes: kv + llm.VRAMScratchBytes, HostBytes: llm.PhysicalMemoryBytes(),
	})
	const minArena = 64 << 20 // SetMaxBytes treats 0 as "no cap"
	budget := plan.ArenaBytes(floorBytes)
	if err != nil {
		m.opts.Logf("⚠️ [Switch] %v\n", err)
		budget = 0
	}
	budget = max(budget, minArena)
	m.arena.SetMaxBytes(budget)
	m.opts.Logf("%s; weight arena capped at %.2f GB\n", plan, float64(budget)/(1<<30))
}

// promote grows lm from its floor toward full residency through the arena,
// unless a later ActivateModel has already superseded this one.
func (m *Manager) promote(seq int64, lm *LoadedModel) {
	if m.seq.Load() != seq || lm == nil || lm.Pipe == nil {
		return
	}
	start := time.Now()
	if err := lm.Pipe.ClaimArena(lm.promoteCtx); err != nil {
		m.opts.Logf("⚠️ [Switch] claim arena: %v\n", err)
		return
	}
	<-lm.Pipe.Promote(lm.promoteCtx)
	if lm.promoteCtx.Err() != nil {
		return // superseded by a switch or closed: not a statement about what fits
	}
	plan := lm.Pipe.ResidencePlan()
	total := len(lm.Pipe.Layouts())
	m.opts.Logf("[Switch] promoted to %d/%d layers resident in %.1fs (arena %.2f GB)\n",
		plan.NumResident, total, time.Since(start).Seconds(), float64(m.arena.Size())/(1<<30))
	if plan.NumResident < total {
		m.opts.Logf("⚠️ [Switch] only %d of %d layers fit in VRAM -- the remaining %d stream from host memory every token (slower).\n",
			plan.NumResident, total, total-plan.NumResident)
	}
}

// startPromote runs promote in the background, tracked by lm.promoting so that
// closing lm waits for it.
func (m *Manager) startPromote(seq int64, lm *LoadedModel) {
	lm.promoting.Add(1)
	go func() {
		defer lm.promoting.Done()
		m.promote(seq, lm)
	}()
}

// setLastErr records err as the most recently finished attempt outcome for
// model id, for ListModel and GetModel to report to a poller.
func (m *Manager) setLastErr(id string, err error) {
	m.mu.Lock()
	m.lastErr, m.lastErrID = err, id
	m.mu.Unlock()
}

// park keeps lm prefix cache in host memory so a later switch back to the same
// model continues its conversations instead of re-prefilling them. The switch
// already waits for running generations, so the cache is quiescent here.
func (m *Manager) park(id string, lm *LoadedModel) {
	if lm.Pipe == nil {
		return
	}
	start := time.Now()
	pk, err := lm.Pipe.ParkKV()
	if err != nil {
		m.opts.Logf("[Switch] could not park %s KV cache: %v\n", id, err)
		return
	}
	if pk == nil {
		return
	}
	m.mu.Lock()
	m.parked[id] = pk
	total := int64(0)
	for _, p := range m.parked {
		total += p.Bytes()
	}
	for total > parkedBudgetBytes {
		worst, worstTokens := "", int(^uint(0)>>1)
		for pid, p := range m.parked {
			if pid != id && p.Tokens() < worstTokens {
				worst, worstTokens = pid, p.Tokens()
			}
		}
		if worst == "" {
			break
		}
		total -= m.parked[worst].Bytes()
		delete(m.parked, worst)
	}
	m.mu.Unlock()
	m.opts.Logf("[Switch] parked %s KV cache: %d cached tokens, %.2f GB host, %.1fs\n", id, pk.Tokens(), float64(pk.Bytes())/(1<<30), time.Since(start).Seconds())
}

// takeParked hands over (and forgets) the parked cache for id, nil if none.
func (m *Manager) takeParked(id string) *llm.ParkedKV {
	m.mu.Lock()
	defer m.mu.Unlock()
	pk := m.parked[id]
	delete(m.parked, id)
	return pk
}
