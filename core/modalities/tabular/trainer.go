package tabular

import (
	"context"
	"errors"
	"maps"
	"strings"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/training/mlp"
	"github.com/siherrmann/modelrunner/model"
)

// Trainer trains tabular models (MLPs on feature vectors) on one device. The pipelines it returns run on that device, so close them before
// the trainer.
type Trainer struct {
	dev mlp.Device
}

// NewTrainer opens the device of platform (PLATFORM_AUTO: a GPU when available, else the CPU reference device; PLATFORM_CPU: the CPU).
func NewTrainer(platform gpuer.Platform) (*Trainer, error) {
	dev, err := mlp.NewDevice(platform)
	if err != nil {
		return nil, err
	}
	return &Trainer{dev: dev}, nil
}

// Device returns the device name ("metal", "cpu", ...).
func (t *Trainer) Device() string { return t.dev.Name() }

// Close releases the device.
func (t *Trainer) Close() error { return t.dev.Close() }

// CreatePredictor trains a new model of p.Spec on p.Train, stopping early on p.Val (an empty Val trains all epochs) with p.Options (nil:
// model.DefaultTabularTrainOptions), and returns it as a pipeline together with the training history. p.Meta and p.Features (as
// "features", comma separated) are stored with the model. Save the pipeline to keep the model.
func (t *Trainer) CreatePredictor(ctx context.Context, p *model.Predictor) (*Pipeline, *model.TabularHistory, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	o := model.DefaultTabularTrainOptions()
	if p.Options != nil {
		o = *p.Options
	}
	if o.Epochs <= 0 || o.BatchSize <= 0 {
		return nil, nil, errors.New("tabular: TabularTrainOptions needs Epochs and BatchSize (start from model.DefaultTabularTrainOptions)")
	}
	m, err := mlp.NewMLP(p.Spec, o.Seed)
	if err != nil {
		return nil, nil, err
	}
	maps.Copy(m.Meta, p.Meta)
	if len(p.Features) > 0 {
		m.Meta["features"] = strings.Join(p.Features, ",")
	}
	cfg := mlp.DefaultConfig()
	cfg.Epochs, cfg.BatchSize, cfg.Seed, cfg.Patience, cfg.PosWeight, cfg.Log = o.Epochs, o.BatchSize, o.Seed, o.Patience, o.PosWeight, o.Log
	cfg.Optimizer.LR, cfg.Optimizer.WeightDecay = o.LR, o.WeightDecay
	h, err := mlp.Fit(t.dev, m, p.Train, p.Val, cfg)
	if err != nil {
		return nil, nil, err
	}
	pl, err := newPipeline(m, t.dev)
	if err != nil {
		return nil, nil, err
	}
	return pl, h, nil
}
