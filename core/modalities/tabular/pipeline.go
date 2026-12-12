// Package tabular trains (Trainer) and runs (Pipeline) tabular models: MLPs on feature vectors, built on modelrunner/training/mlp, on the
// GPU through gpuer's training kernels or on the CPU reference device. The facade reaches a Pipeline as the engine of a model of kind
// prediction; the methods carry the facade's names.
package tabular

import (
	"context"
	"fmt"
	"maps"
	"strings"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/training/mlp"
	"github.com/siherrmann/modelrunner/model"
)

// Pipeline is a loaded tabular model. Safe for concurrent use.
type Pipeline struct {
	mlp      *mlp.MLP
	mu       sync.Mutex
	dev      mlp.Device
	net      *mlp.Network
	ownsDev  bool
	features []string
}

// MAX_BATCH is the batch size of one forward pass.
const MAX_BATCH = 1024

// NewPipeline loads a model file (safetensors from mlp.MLP.Save) onto the platform.
// PLATFORM_AUTO uses a GPU when one is available and the CPU reference device otherwise.
func NewPipeline(modelPath string, platform gpuer.Platform) (*Pipeline, error) {
	m, err := mlp.LoadMLP(modelPath)
	if err != nil {
		return nil, err
	}
	dev, err := mlp.NewDevice(platform)
	if err != nil {
		return nil, err
	}
	p, err := newPipeline(m, dev)
	if err != nil {
		_ = dev.Close()
		return nil, err
	}
	p.ownsDev = true
	return p, nil
}

// GetPredictor reads the model file at path without loading it onto a device: its spec, its metadata and the feature names stored in it.
func GetPredictor(path string) (*model.Predictor, error) {
	m, err := mlp.LoadMLP(path)
	if err != nil {
		return nil, err
	}
	return &model.Predictor{Path: path, Spec: m.Spec, Features: features(m), Meta: maps.Clone(m.Meta)}, nil
}

// features are the feature names stored with m ("features", comma separated), nil when there are none.
func features(m *mlp.MLP) []string {
	if f := m.Meta["features"]; f != "" {
		return strings.Split(f, ",")
	}
	return nil
}

// newPipeline runs an in-memory model on dev (dev is not closed by Close).
func newPipeline(m *mlp.MLP, dev mlp.Device) (*Pipeline, error) {
	net, err := mlp.NewNetwork(dev, m, MAX_BATCH, false)
	if err != nil {
		return nil, err
	}
	return &Pipeline{mlp: m, dev: dev, net: net, features: features(m)}, nil
}

// Device returns the device name ("metal", "cpu", ...).
func (p *Pipeline) Device() string { return p.dev.Name() }

// Spec returns the model's architecture and task.
func (p *Pipeline) Spec() model.TabularSpec { return p.mlp.Spec }

// Meta returns the metadata stored with the model.
func (p *Pipeline) Meta() map[string]string { return maps.Clone(p.mlp.Meta) }

// Save writes the model (safetensors) so NewPipeline can load it again.
func (p *Pipeline) Save(path string) error { return p.mlp.Save(path) }

// EvaluatePredictor is the area under the ROC curve of a binary model's predictions on ds (ties averaged).
func (p *Pipeline) EvaluatePredictor(ctx context.Context, ds model.TabularDataset) (float64, error) {
	if p.mlp.Spec.Task != model.TABULAR_BINARY || p.mlp.Spec.Outputs != 1 {
		return 0, fmt.Errorf("tabular: the evaluation needs a binary model with one output, got %s with %d", p.mlp.Spec.Task, p.mlp.Spec.Outputs)
	}
	out, err := p.CreatePrediction(ctx, ds.X)
	if err != nil {
		return 0, err
	}
	scores := make([]float32, len(out))
	for i, r := range out {
		scores[i] = r[0]
	}
	return mlp.AUC(scores, ds.Y), nil
}

// Features returns the feature names stored with the model (may be nil).
func (p *Pipeline) Features() []string { return p.features }

// CreatePrediction returns one prediction row per input row: probabilities for binary / multiclass models, values for regression.
func (p *Pipeline) CreatePrediction(ctx context.Context, x [][]float32) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	for i, r := range x {
		if len(r) != p.mlp.Spec.Inputs {
			return nil, fmt.Errorf("row %d has %d features, the model needs %d", i, len(r), p.mlp.Spec.Inputs)
		}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.net == nil {
		return nil, fmt.Errorf("pipeline closed")
	}
	flat, err := p.net.Predict(p.mlp, x)
	if err != nil {
		return nil, err
	}
	o := p.mlp.Spec.Outputs
	out := make([][]float32, len(x))
	for i := range out {
		out[i] = flat[i*o : (i+1)*o]
	}
	return out, nil
}

// Close releases device buffers (and the device when the pipeline opened it).
func (p *Pipeline) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.net == nil {
		return nil
	}
	p.net.Close()
	p.net = nil
	if p.ownsDev {
		return p.dev.Close()
	}
	return nil
}
