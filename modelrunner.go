// Package modelrunner runs AI models locally on the GPU of the machine (Metal,
// CUDA, ROCm, or the CPU): language and vision-language models, image
// diffusion, speech recognition and synthesis, embeddings, rankings,
// extraction and segmentation, tabular models; it trains low-rank adapters
// and tabular models and keeps an endless memory per user.
//
// The API interface is the contract and *ModelRunner its one implementation:
// Open it with Options, load a model with CreateModel and run it with the
// Create call of its result (CreateCompletion, CreateImage, ...), then Close.
package modelrunner

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/model"
)

var _ API = (*ModelRunner)(nil)

// Options configure a ModelRunner: the device every model runs on and where
// what does not fit on it lives. What belongs to one model (its quantization,
// its context window) is a field of model.Model instead.
//
// Parameters:
//   - Platform: the backend (PLATFORM_AUTO picks the best one there is).
//   - Offload: where the weights that do not fit on the device live (RAM, disk
//     or flash); the zero value keeps them in RAM.
//   - QoS: the priority of the device work (QO_S_BACKGROUND keeps the desktop
//     responsive).
//   - GPULimitMB: the most device memory the models may take (0: all there is).
//   - KVOffload: where the KV cache lives: device memory (KV_OFFLOAD_NONE), host
//     memory the device works on in place (KV_OFFLOAD_RAM: more room for weights
//     and context, slower) or a mapped scratch file (KV_OFFLOAD_DISK: only on
//     devices that map host memory).
//   - ChunkStoreDir, ChunkStoreMaxBytes, ChunkStoreHostBytes, ChunkStoreDirect:
//     the persistent KV chunk store of the language models ("" = off), its
//     size on disk (0 = unbounded), its host-RAM tier and whether it reads
//     unbuffered.
//   - MemoryDir: the folder of the endless memory the memory calls and a
//     completion with a user work on ("" = no memory).
//   - Verbose: progress lines of the loaders and trainers on stderr.
type Options struct {
	Platform            gpuer.Platform
	Offload             core.OffloadStorage
	QoS                 backend.GPUQoS
	GPULimitMB          int
	KVOffload           core.KVOffload
	ChunkStoreDir       string
	ChunkStoreMaxBytes  int64
	ChunkStoreHostBytes int64
	ChunkStoreDirect    bool
	MemoryDir           string
	Verbose             bool
}

// ModelRunner is the one implementation of API: the loaded models by id and,
// opened on first use, the endless memory.
type ModelRunner struct {
	o Options

	mu     sync.Mutex
	models map[string]*loaded
	closed bool

	// loader loads the engine of a model: load, which tests replace with a
	// fake so CreateModel runs without a checkpoint.
	loader func(ctx context.Context, m *model.Model) (engine, error)

	// mem is the open endless memory (nil until a memory call opens it);
	// Close closes it.
	mem io.Closer
}

// engine is a loaded model of one kind: the interface of its resource
// (completer, imager, ...) on top of Close.
type engine interface {
	Close() error
}

// loaded is one entry of the model registry. calls counts the calls running on
// the engine, so DeleteModel and Close wait for them before closing it instead
// of holding a lock across a device call. While a create loads the model, e is
// nil and m.Loading is set.
type loaded struct {
	m     model.Model
	e     engine
	calls sync.WaitGroup
}

// Open opens a ModelRunner. It loads nothing: models come with CreateModel.
func Open(ctx context.Context, o Options) (*ModelRunner, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	mr := &ModelRunner{o: o, models: map[string]*loaded{}}
	mr.loader = mr.load
	return mr, nil
}

// Close deletes every model, waiting for the calls running on them, and
// closes the memory. A second Close does nothing.
func (mr *ModelRunner) Close(ctx context.Context) error {
	mr.mu.Lock()
	if mr.closed {
		mr.mu.Unlock()
		return nil
	}
	mr.closed = true
	models := mr.models
	mr.models = map[string]*loaded{}
	mem := mr.mem
	mr.mem = nil
	mr.mu.Unlock()

	var errs []error
	for id, l := range models {
		if l.e == nil {
			continue
		}
		l.calls.Wait()
		if err := l.e.Close(); err != nil {
			errs = append(errs, fmt.Errorf("close model %s: %w", id, err))
		}
	}
	if mem != nil {
		if err := mem.Close(); err != nil {
			errs = append(errs, fmt.Errorf("close memory: %w", err))
		}
	}
	return errors.Join(errs...)
}

// engineOf returns the engine of the model id as the interface T of a
// resource, with a call counted on it, and the function that ends the call.
// It is ErrNotFound for an id that is not loaded and ErrKind for a model of
// another kind.
func engineOf[T any](mr *ModelRunner, id string) (T, func(), error) {
	var zero T
	mr.mu.Lock()
	defer mr.mu.Unlock()
	l, ok := mr.models[id]
	if !ok || l.e == nil {
		return zero, nil, fmt.Errorf("model %q: %w", id, model.ErrNotFound)
	}
	t, ok := l.e.(T)
	if !ok {
		return zero, nil, fmt.Errorf("model %q is a %s model: %w", id, l.m.Kind, model.ErrKind)
	}
	l.calls.Add(1)
	return t, l.calls.Done, nil
}
