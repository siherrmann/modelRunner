package audio

import (
	"context"
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	mediaudio "github.com/siherrmann/modelrunner/core/media/audio"
)

// AudioPipeline is speech-to-text (STT): the mel features of Processor through
// the Conformer acoustic model and its CTC or RNNT decoder in Runner.
// Text-to-speech is modalities/tts.
type AudioPipeline struct {
	Processor *mediaudio.AudioProcessor
	Runner    *AudioModelRunner
	Gpuer     *gpuer.Gpuer
	Platform  gpuer.Platform
	Task      string // "stt" (or its alias "transcribe")
	ModelPath string

	// stream is the device stream of the compiled programs (graph capture needs a non-null stream); destroyed by Close.
	stream backend.Stream
}

// AudioInput represents input options for speech pipelines.
type AudioInput struct {
	PCM       []float32 // Audio samples for STT
	FilePath  string    // Path to a WAV or MP3 audio file
	Task      string    // "stt" (or its alias "transcribe")
	ModelPath string    // Path to GGUF/Safetensors model

	// Language selects the RNNT language-ID prompt (nvidia/nemotron-3.5-
	// asr-streaming-0.6b only) by locale string, e.g. "en-US" or "fr" --
	// looked up in the checkpoint's own AudioModelRunner.PromptDictionary.
	// Empty uses the checkpoint's own default (Spec.Audio.DefaultPromptID,
	// "auto" for this model). Ignored by CTC checkpoints.
	Language string
}

func NewAudioPipeline(task string, platform gpuer.Platform) *AudioPipeline {
	return NewAudioPipelineWithRunner(task, platform, "")
}

func NewAudioPipelineWithRunner(task string, platform gpuer.Platform, modelPath string) *AudioPipeline {
	spec := PeekAudioSpec(modelPath)
	nMels := 80
	if spec != nil && spec.Audio != nil && spec.Audio.NMels > 0 {
		nMels = spec.Audio.NMels
	}
	processor := mediaudio.NewAudioProcessor(16000, nMels, 512, 160)
	pre := PeekPreprocessor(modelPath)
	processor.Preemphasis = pre.Preemphasis
	processor.Normalize = pre.Normalize
	processor.SetWindowPeriodic(pre.WindowPeriodic)
	if !processor.Normalize {
		// A normalize=NA checkpoint sees the raw log-mel level, and quiet input
		// degrades it (Nemotron: LibriSpeech WER 65% at -34 dB), so quiet audio
		// is boosted to an RMS of 0.15 before the front end; audio at or above
		// that level reaches it unchanged, exactly as NeMo computes it.
		processor.RMSNormalizeTarget = 0.15
		processor.RMSBoostOnly = true
	}
	fb := PeekMelFilterbank(modelPath, nMels, processor.NFFT/2+1)
	window := PeekMelWindow(modelPath, processor.WinLength)
	if fb != nil || window != nil {
		processor.SetPrecomputedFBAndWindow(fb, window)
	}

	ap := &AudioPipeline{
		Processor: processor,
		Platform:  platform,
		Task:      task,
		ModelPath: modelPath,
	}

	g, errEng := gpuer.New(platform)
	if errEng == nil && g != nil && g.Driver != nil {
		ap.Gpuer = g
		stream, errStream := g.Driver.CreateStream()
		if errStream != nil {
			stream = nil
		}
		ap.stream = stream
		ap.Runner = NewAudioModelRunner(g.Driver, g.Engine, stream, nil, modelPath)
		processor.UseGPU(g.Engine, backend.DriverContext{Driver: g.Driver, Stream: stream})
	} else {
		ap.Runner = NewAudioModelRunner(nil, nil, nil, nil, modelPath)
	}

	return ap
}

// parseAudioInput is the AudioInput of an input of Run: samples, the path of an
// audio file or an AudioInput.
func parseAudioInput(input any) (AudioInput, error) {
	switch v := input.(type) {
	case []float32:
		return AudioInput{PCM: v, Task: "stt"}, nil
	case string:
		return AudioInput{FilePath: v, Task: "stt"}, nil
	case AudioInput:
		return v, nil
	default:
		return AudioInput{}, fmt.Errorf("invalid input type %T for AudioPipeline", input)
	}
}

// CreateTranscription transcribes the speech of inp: its samples or its audio
// file, with the model of inp or else of the pipeline.
func (p *AudioPipeline) CreateTranscription(ctx context.Context, inp AudioInput) (string, error) {
	mPath := inp.ModelPath
	if mPath == "" {
		mPath = p.ModelPath
	}
	if mPath == "" {
		return "", fmt.Errorf("audio execution error: model file is not specified; explicit user model input is required via --model or --model-dir")
	}

	var melRes any
	var errProc error
	if len(inp.PCM) > 0 {
		melRes, errProc = p.Processor.Process(ctx, inp.PCM)
	} else if inp.FilePath != "" {
		melRes, errProc = p.Processor.Process(ctx, inp.FilePath)
	} else {
		return "", fmt.Errorf("empty audio PCM and FilePath input for Speech-to-Text")
	}
	if errProc != nil {
		return "", fmt.Errorf("audio mel-spectrogram processing failed: %w", errProc)
	}

	melSpec, ok := melRes.([][]float32)
	if !ok {
		return "", fmt.Errorf("unexpected mel-spectrogram output format %T", melRes)
	}

	if p.Runner == nil {
		return "", fmt.Errorf("audio runner not initialized")
	}

	transcription, errRun := p.Runner.Run(ctx, melSpec, inp.Language)

	if errRun != nil {
		return "", fmt.Errorf("nemotron audio model inference failed: %w", errRun)
	}
	return transcription, nil
}

func (p *AudioPipeline) Run(ctx context.Context, input any) (any, error) {
	inp, err := parseAudioInput(input)
	if err != nil {
		return nil, err
	}

	task := inp.Task
	if task == "" {
		task = p.Task
	}

	switch task {
	case "stt", "transcribe", "":
		return p.CreateTranscription(ctx, inp)
	}

	return nil, fmt.Errorf("unknown audio task: %s", task)
}

func (p *AudioPipeline) Close() error {
	if p.Processor != nil {
		p.Processor.ReleasePrograms()
	}
	if p.Runner != nil {
		_ = p.Runner.Close()
	}
	if p.stream != nil && p.Gpuer != nil {
		_ = p.Gpuer.Driver.DestroyStream(p.stream)
		p.stream = nil
	}
	// The pipeline created its own device context (NewAudioPipelineWithRunner): tearing it down returns the context, the kernel module and the BLAS
	// handle that a closed pipeline otherwise leaked on every load. Gpuer.Close empties the Gpuer, so a second Close does nothing.
	if p.Gpuer != nil {
		_ = p.Gpuer.Close()
	}
	return nil
}
