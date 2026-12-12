package modelrunner

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	"github.com/siherrmann/modelrunner/model"
)

// adapterSetter is a loaded model whose low-rank adapter can change without
// a reload: UpdateModel sets it (an empty path removes it).
type adapterSetter interface {
	SetAdapter(path string, scale float32) error
}

// tokenCounter is a loaded model that counts the tokens of a prompt as its
// chat template formats it.
type tokenCounter interface {
	CountToken(text string) (int, error)
}

// CreateModel loads the checkpoint m names and keeps it under m.ID (the base
// name of m.Path when empty). The id is taken before the load starts, so a
// second create of it fails at once instead of loading twice.
func (mr *ModelRunner) CreateModel(ctx context.Context, m *model.Model) (*model.Model, error) {
	if err := model.Validate(m, model.TAG_CREATE); err != nil {
		return nil, err
	}
	out := *m
	if out.ID == "" {
		out.ID = strings.TrimSuffix(filepath.Base(out.Path), filepath.Ext(out.Path))
	}
	out.Loading = true

	mr.mu.Lock()
	if mr.closed {
		mr.mu.Unlock()
		return nil, fmt.Errorf("create model %q: the model runner is closed", out.ID)
	}
	if _, ok := mr.models[out.ID]; ok {
		mr.mu.Unlock()
		return nil, fmt.Errorf("model %q: %w", out.ID, model.ErrExists)
	}
	mr.models[out.ID] = &loaded{m: out}
	mr.mu.Unlock()

	e, err := mr.loader(ctx, &out)
	mr.mu.Lock()
	defer mr.mu.Unlock()
	if err != nil {
		delete(mr.models, out.ID)
		return nil, fmt.Errorf("create model %q: %w", out.ID, err)
	}
	out.Loading, out.Active = false, true
	mr.models[out.ID] = &loaded{m: out, e: e}
	return &out, nil
}

// load loads the engine of m's kind. A loader fills what it learns of the
// checkpoint into m (Architecture).
func (mr *ModelRunner) load(ctx context.Context, m *model.Model) (engine, error) {
	switch m.Kind {
	case model.KIND_COMPLETION:
		return mr.loadCompletion(ctx, m)
	case model.KIND_IMAGE:
		return mr.loadImage(ctx, m)
	case model.KIND_TRANSCRIPTION:
		return mr.loadTranscription(ctx, m)
	case model.KIND_SPEECH:
		return mr.loadSpeech(ctx, m)
	case model.KIND_EMBEDDING:
		return mr.loadEmbedding(ctx, m)
	case model.KIND_RANKING:
		return mr.loadRanking(ctx, m)
	case model.KIND_EXTRACTION:
		return mr.loadExtraction(ctx, m)
	case model.KIND_SEGMENTATION:
		return mr.loadSegmentation(ctx, m)
	case model.KIND_PREDICTION:
		return mr.loadPrediction(ctx, m)
	case model.KIND_ADAPTER:
		return mr.loadAdapter(ctx, m)
	}
	return nil, fmt.Errorf("kind %q: %w", m.Kind, model.ErrInvalid)
}

// UpdateModel sets the adapter of a loaded model (an empty Adapter removes
// it); the other fields of a model need a reload and are not changed here.
func (mr *ModelRunner) UpdateModel(ctx context.Context, m *model.Model) (*model.Model, error) {
	if err := model.Validate(m, model.TAG_UPDATE); err != nil {
		return nil, err
	}
	s, done, err := engineOf[adapterSetter](mr, m.ID)
	if err != nil {
		return nil, err
	}
	defer done()
	if err := s.SetAdapter(m.Adapter, m.AdapterScale); err != nil {
		return nil, fmt.Errorf("update model %q: %w", m.ID, err)
	}
	mr.mu.Lock()
	defer mr.mu.Unlock()
	l := mr.models[m.ID]
	l.m.Adapter, l.m.AdapterScale = m.Adapter, m.AdapterScale
	out := l.m
	return &out, nil
}

// DeleteModel unloads the model id once the calls running on it are done.
func (mr *ModelRunner) DeleteModel(ctx context.Context, id string) error {
	mr.mu.Lock()
	l, ok := mr.models[id]
	if !ok || l.e == nil {
		mr.mu.Unlock()
		return fmt.Errorf("model %q: %w", id, model.ErrNotFound)
	}
	delete(mr.models, id)
	mr.mu.Unlock()

	l.calls.Wait()
	if err := l.e.Close(); err != nil {
		return fmt.Errorf("delete model %q: %w", id, err)
	}
	return nil
}

// GetModel returns the model id, loaded or loading.
func (mr *ModelRunner) GetModel(ctx context.Context, id string) (*model.Model, error) {
	mr.mu.Lock()
	defer mr.mu.Unlock()
	l, ok := mr.models[id]
	if !ok {
		return nil, fmt.Errorf("model %q: %w", id, model.ErrNotFound)
	}
	out := l.m
	return &out, nil
}

// ListModel returns the models, loaded or loading, sorted by id.
func (mr *ModelRunner) ListModel(ctx context.Context, filter model.ModelFilter) ([]model.Model, error) {
	if err := model.Validate(&filter, model.TAG_LIST); err != nil {
		return nil, err
	}
	mr.mu.Lock()
	defer mr.mu.Unlock()
	out := make([]model.Model, 0, len(mr.models))
	for _, l := range mr.models {
		if filter.Kind != "" && l.m.Kind != filter.Kind {
			continue
		}
		if filter.Active && !l.m.Active {
			continue
		}
		out = append(out, l.m)
	}
	slices.SortFunc(out, func(a, b model.Model) int { return strings.Compare(a.ID, b.ID) })
	return out, nil
}

// CountToken counts the tokens of text as the model id's chat template formats
// it as a prompt.
func (mr *ModelRunner) CountToken(ctx context.Context, id, text string) (int, error) {
	c, done, err := engineOf[tokenCounter](mr, id)
	if err != nil {
		return 0, err
	}
	defer done()
	n, err := c.CountToken(text)
	if err != nil {
		return 0, fmt.Errorf("count tokens of model %q: %w", id, err)
	}
	return n, nil
}
