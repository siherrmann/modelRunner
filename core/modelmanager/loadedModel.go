package modelmanager

import (
	"context"
	"fmt"
	"log/slog"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/vlm"
	"github.com/siherrmann/modelrunner/model"
)

// Loader loads the model md at its minimal floor, backed by arena and continuing the
// parked prefix cache if there is one. The default is LoadModelAtFloor; tests
// and hosts without a GPU inject their own. A Loader may return a LoadedModel
// with a nil Pipe: the manager then skips every step that needs a runner
// (parking, arena sizing, promotion).
type Loader func(ctx context.Context, md model.Model, arena *llm.SharedWeightArena, parked *llm.ParkedKV) (*LoadedModel, error)

// LoadedModel is one loaded pipeline of the manager. Only the ACTIVE model is
// ever loaded. Measured on a 16 GB card, a model that is merely parked still
// costs 1.2 GB (Bonsai) to 6.6 GB (Gemma from safetensors) of VRAM -- its
// embedding / LM-head / per-layer-embedding tables, not its layers -- so four
// parked models alone fill the card before a single weight or KV byte of the
// active one fits. So a switch unloads the previous model completely and loads
// the next one; loading at the minimal floor takes 1-3 s.
//
// The host builds whatever it needs on top of Pipe in Options.Prepare, keeps it
// in Host, and registers its teardown with OnClose.
type LoadedModel struct {
	// Model is the catalogue entry that was loaded.
	Model model.Model
	// Pipe is the loaded runner.
	Pipe *llm.ModelRunner
	// MaxBatch is the number of KV rows (conversations) the pipeline was loaded with.
	MaxBatch int
	// KVBudgetBytes is what the KV cache of this model was given.
	KVBudgetBytes int64
	// Host is free for the host to attach its own state (set in Prepare).
	Host any

	ctx    context.Context
	cancel context.CancelFunc

	mu       sync.Mutex
	cleanups []func()

	// promoteCtx bounds the background climb to full residency (see promote); close
	// cancels it and waits on promoting, so a runner is never torn down while that
	// climb is still writing into its weight chunks or the shared arena.
	promoteCtx    context.Context
	promoteCancel context.CancelFunc
	promoting     sync.WaitGroup
}

// NewLoadedModel wraps a loaded pipeline (nil in tests) whose lifetime is bound
// to ctx. Custom Loaders use it; the default loader does too.
func NewLoadedModel(ctx context.Context, md model.Model, pipe *llm.ModelRunner, maxBatch int) *LoadedModel {
	lmCtx, cancel := context.WithCancel(ctx)
	promoteCtx, promoteCancel := context.WithCancel(ctx)
	return &LoadedModel{
		Model: md, Pipe: pipe, MaxBatch: maxBatch, KVBudgetBytes: md.KVBudgetBytes,
		ctx: lmCtx, cancel: cancel, promoteCtx: promoteCtx, promoteCancel: promoteCancel,
	}
}

// Context is cancelled when the model is closed; hosts run their per-model
// goroutines (a scheduler loop) under it.
func (m *LoadedModel) Context() context.Context { return m.ctx }

// OnClose registers fn to run when the model is closed, after its context is
// cancelled and before the pipeline is released (last registered runs first).
func (m *LoadedModel) OnClose(fn func()) {
	m.mu.Lock()
	m.cleanups = append(m.cleanups, fn)
	m.mu.Unlock()
}

// stopPromote ends the background promotion and waits until it has returned.
func (m *LoadedModel) stopPromote() {
	m.promoteCancel()
	m.promoting.Wait()
}

// Close stops the background promotion, cancels the model context, runs the
// registered cleanups and releases the pipeline resources.
func (m *LoadedModel) Close() {
	m.stopPromote()
	m.cancel()
	m.mu.Lock()
	cleanups := m.cleanups
	m.cleanups = nil
	m.mu.Unlock()
	for i := len(cleanups) - 1; i >= 0; i-- {
		cleanups[i]()
	}
	if m.Pipe != nil {
		_ = m.Pipe.Close()
	}
}

// LoadModelAtFloor loads md at the smallest VRAM residency floor the
// planner accepts (llm.RunnerOptions.MinimalFloor), streaming cold layers from
// disk via core.OFFLOAD_DISK and backing every layer beyond the floor with
// arena -- see Manager.ActivateModel for how the model grows beyond this floor
// once it is the active one. packedCacheDir is llm.RunnerOptions.PackedCacheDir.
func LoadModelAtFloor(ctx context.Context, md model.Model, arena *llm.SharedWeightArena, parked *llm.ParkedKV, packedCacheDir string) (*LoadedModel, error) {
	// One KV region per batch row: a conversation prompt prefix stays cached in
	// its region between turns (llm.RunnerOptions.KVCacheSeqs).
	maxBatch := md.MaxBatch
	if maxBatch <= 0 {
		maxBatch = DEFAULT_MAX_BATCH
	}
	kvOffload, err := core.ParseKVOffload(md.KVOffload)
	if err != nil {
		return nil, fmt.Errorf("failed to load %s: %w", md.Path, err)
	}
	pipe, err := llm.NewModelRunner(md.Path, llm.RunnerOptions{
		Platform:       gpuer.PLATFORM_AUTO,
		OffloadStorage: core.OFFLOAD_DISK,
		PinnedRatio:    md.PinnedRatio,
		WeightQuant:    md.WeightQuant,
		KVQuant:        md.KVQuant,
		LoRARank:       md.LoRARank,
		LoRATargets:    md.LoRATargets,
		LoRAMinLayer:   md.LoRAMinLayer,
		BlockDiffusion: llm.BlockDiffusionOptions{BlockSize: md.BlockSize, StepsPerBlock: md.BlockSteps},
		KVBudgetBytes:  md.KVBudgetBytes,
		ContextLength:  md.ContextLength,
		KVCacheSeqs:    maxBatch,
		ParkedKV:       parked,
		PackedCacheDir: packedCacheDir,
		QoS:            backend.QO_S_DEFAULT,
		KVOffload:      kvOffload,
		MinimalFloor:   true,
		Arena:          arena,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to load %s: %w", md.Path, err)
	}
	if err := vlm.GiveSenses(pipe, md.Path); err != nil {
		slog.Warn("the model cannot see or hear", "model", md.ID, "error", err)
	}
	return NewLoadedModel(ctx, md, pipe, maxBatch), nil
}
