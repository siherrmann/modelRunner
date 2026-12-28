// Package finetune trains LoRA adapters for GGUF language models on modelrunner's training engine (modelrunner/training): a FineTuner opens
// a model once and then trains, evaluates, learns online, benchmarks and scores choices on it. The facade reaches it as the engine of a
// model of kind adapter; its methods carry the facade's names, options and results are the types of modelrunner/model.
package finetune

import (
	"errors"
	"fmt"
	"io"
	"sync"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/device"
	"github.com/siherrmann/modelrunner/core/training/lora"
	"github.com/siherrmann/modelrunner/core/training/weights"
	"github.com/siherrmann/modelrunner/model"
)

// Options configures New.
type Options struct {
	// Platform runs the training graph on a gpuer device (PLATFORM_AUTO picks one); PLATFORM_CPU trains on the host.
	Platform gpuer.Platform
	// ReserveMB is device memory kept free for scratch buffers and activations while the weights are placed (0 = 3072).
	ReserveMB int
	// Log receives progress lines (model loading, device placement, evaluations); nil discards them.
	Log io.Writer
}

// FineTuner is an opened model ready for training: its weights (device-backed when a device is used), architecture, tokenizer and the
// adapter currently attached (none at first). Its methods are safe for concurrent use: mu runs one at a time, since all of them share the
// attached adapter and the device.
type FineTuner struct {
	mu     sync.Mutex
	opts   Options
	gguf   *weights.GGUF
	dev    *device.Session // nil on the host
	spec   arch.Spec
	model  *arch.Model
	tok    *text.BPETokenizer // nil when the model has no tokenizer
	ad     *lora.Adapter      // attached adapter, nil for the base model
	path   string             // the adapter file SetAdapter chose ("" = the base model), attached again after every training call
	closed bool
}

// New opens the GGUF model at path. When the platform is not the CPU but no usable device is found, it falls back to the host and says so
// in the log; a device that is found but cannot run the training kernels is an error (no silent host execution).
func New(path string, opts Options) (*FineTuner, error) {
	if opts.ReserveMB == 0 {
		opts.ReserveMB = 3072
	}
	g, err := weights.Open(path)
	if err != nil {
		return nil, err
	}
	f := &FineTuner{opts: opts, gguf: g}
	if f.spec, err = g.Spec(); err != nil {
		_ = f.Close()
		return nil, err
	}
	var w arch.Weights = g
	if opts.Platform != gpuer.PLATFORM_CPU {
		if dev, derr := device.NewSession(opts.Platform); derr != nil {
			f.logf("finetune: no device (%v), using the CPU\n", derr)
		} else {
			f.dev = dev
			if rerr := dev.Reserve(int64(opts.ReserveMB) << 20); rerr != nil {
				f.logf("finetune: %v (continuing without a reserve)\n", rerr)
			}
			w = dev.Provider(g)
			f.logf("finetune: projections on %s\n", dev.Name())
		}
	}
	if f.model, err = arch.Build(f.spec, w); err != nil {
		_ = f.Close()
		return nil, err
	}
	if f.dev != nil {
		f.dev.FinishLoading()
		res, str, n := f.dev.Stats()
		f.logf("finetune: %d MB of weights resident on the device, %d MB (%d matrices) streamed per pass\n", res, str, n)
		if err := f.dev.CanExecute(); err != nil {
			_ = f.Close()
			return nil, fmt.Errorf("finetune: the %s device cannot run the training kernels (%w); use the cpu platform", f.dev.Name(), err)
		}
		f.model.Device = f.dev
	}
	if tok, terr := llm.LoadTokenizer(g.R); terr == nil {
		f.tok = tok
	}
	return f, nil
}

// Close releases the device and unmaps the model file. It is safe to call twice.
func (f *FineTuner) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return nil
	}
	f.closed = true
	var errs []error
	if f.dev != nil {
		errs = append(errs, f.dev.Close())
	}
	errs = append(errs, f.gguf.Close())
	return errors.Join(errs...)
}

// Info describes the opened architecture and where it runs.
func (f *FineTuner) Info() model.TrainModelInfo {
	s := f.spec
	dev := "cpu"
	if f.dev != nil {
		dev = f.dev.Name()
	}
	return model.TrainModelInfo{
		Name: s.Name, Vocab: s.Vocab, Hidden: s.Hidden, Layers: s.Layers, Heads: s.NHeads, KVHeads: s.NKV, HeadDim: s.HeadDim, FFN: s.FFN,
		Norm: string(s.Norm), QKNorm: s.QKNorm, PostAttn: s.PostAttnNorm, PostFFN: s.PostFFNNorm, QKVBias: s.QKVBias, Tied: s.TiedHead,
		AttnSoftcap: s.AttnSoftcap, FinalSoftcap: s.FinalSoftcap, RopeTheta: s.RopeTheta, Device: dev,
	}
}

// logf writes a progress line to Options.Log, if any.
func (f *FineTuner) logf(format string, args ...any) {
	if f.opts.Log != nil {
		fmt.Fprintf(f.opts.Log, format, args...)
	}
}
