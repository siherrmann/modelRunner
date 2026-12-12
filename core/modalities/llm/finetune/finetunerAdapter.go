package finetune

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/training/data"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/model"
)

// SetAdapter attaches the adapter file at path ("" = the base model): the adapter CreateChoice runs with and the one every training call
// attaches again when it is done. The training graph runs an adapter at the scale stored in its file, so scale must be 0 or 1.
func (f *FineTuner) SetAdapter(path string, scale float32) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if scale != 0 && scale != 1 {
		return fmt.Errorf("finetune: adapter scale %v: %w (the training graph runs an adapter at its stored scale)", scale, model.ErrInvalid)
	}
	if path == "" {
		f.clearAdapter()
	} else if err := f.useAdapter(path); err != nil {
		return err
	}
	f.path = path
	return nil
}

// restore attaches the adapter SetAdapter chose again, after a call that attached its own.
func (f *FineTuner) restore() error {
	if f.path == "" {
		f.clearAdapter()
		return nil
	}
	return f.useAdapter(f.path)
}

// useAdapter attaches the adapter file at path, replacing an attached one.
func (f *FineTuner) useAdapter(path string) error {
	f.clearAdapter()
	ad, _, err := lora.Load(f.model, path)
	if err != nil {
		return err
	}
	f.ad = ad
	return nil
}

// clearAdapter detaches the attached adapter: the model is the base model again.
func (f *FineTuner) clearAdapter() {
	if f.ad != nil {
		f.ad.Detach(f.model)
		f.ad = nil
	}
}

// newAdapter attaches a fresh adapter of the given shape (replacing an attached one).
func (f *FineTuner) newAdapter(o model.LoRAOptions) (*lora.Adapter, error) {
	f.clearAdapter()
	ad, err := lora.Apply(f.model, lora.Config{Rank: o.Rank, Alpha: float32(o.Alpha), Targets: o.Targets, MinLayer: o.MinLayer, Seed: o.Seed})
	if err != nil {
		return nil, err
	}
	f.ad = ad
	return ad, nil
}

// enableFrozenCache turns on the cache of the frozen layers below the first adapted layer.
func (f *FineTuner) enableFrozenCache(o model.FrozenCacheOptions) {
	f.model.EnableFrozenCache(o.DeviceMB)
	f.model.EnableFrozenHostCache(o.HostMB)
}

// examples converts the examples to sequences with the model's tokenizer.
func (f *FineTuner) examples(exs []model.TrainExample, bos bool) ([]data.Example, error) {
	var enc data.Encoder
	if f.tok != nil {
		enc = f.tok
	}
	return data.FromTrainExamples(exs, enc, bos)
}
