package vlm

import (
	"fmt"
	"io"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// The longest side an image is given to a tower with, in pixels.
const (
	// DEFAULT_OLM_OCR_2_LONG_SIDE is what olmOCR-2 recommends for a rendered page.
	DEFAULT_OLM_OCR_2_LONG_SIDE = 1288
	// DEFAULT_QWEN_4_LONG_SIDE gives up to 1600 tokens; the checkpoint allows 16 times as many.
	DEFAULT_QWEN_4_LONG_SIDE = 1288
)

// The prompts for a medium that comes without one.
const (
	DEFAULT_IMAGE_PROMPT = "Describe this image in detail."
	DEFAULT_AUDIO_PROMPT = "Transcribe this audio."
	// DEFAULT_OLM_OCR_2_PROMPT is the prompt olmOCR-2 was trained with (build_no_anchoring_v4_yaml_prompt of allenai/olmocr); another one
	// gives worse structured output.
	DEFAULT_OLM_OCR_2_PROMPT = "Attached is one page of a document that you must process. " +
		"Just return the plain text representation of this document as if you were reading it naturally. Convert equations to LateX and tables to HTML.\n" +
		"If there are any figures or charts, label them with the following markdown syntax ![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n" +
		"Return your output as markdown, with a front matter section on top specifying values for the primary_language, is_rotation_valid, rotation_correction, is_table, and is_diagram parameters."
)

// decoded is a tower on pixels as one on image files.
func decoded(encode func(img *mediaimage.ImageTensor) (backend.DevicePtr, error)) func(*mediaimage.File) (backend.DevicePtr, error) {
	return func(file *mediaimage.File) (backend.DevicePtr, error) {
		img, err := file.Decode()
		if err != nil {
			return nil, err
		}
		return encode(img)
	}
}

// qwenLayout is the layout of the Qwen towers: as many rows as patches after merging, between the marks of an image.
func qwenLayout(p mediaimage.Qwen2VLPreprocessConfig, longSide int) func(int, int) (llm.MediaLayout, error) {
	return func(width, height int) (llm.MediaLayout, error) {
		h, w := limitLongSide(height, width, longSide)
		h, w, err := mediaimage.SmartResize(h, w, p.PatchSize*p.MergeSize, p.MinPixels, p.MaxPixels)
		if err != nil {
			return llm.MediaLayout{}, err
		}
		l := llm.MediaLayout{Open: "<|vision_start|>", Close: "<|vision_end|>", GridT: 1, GridH: h / p.PatchSize, GridW: w / p.PatchSize}
		l.Rows = l.GridH * l.GridW / (p.MergeSize * p.MergeSize)
		return l, nil
	}
}

// qwenEncode runs an image through the Qwen preprocessing and a tower.
func qwenEncode(p mediaimage.Qwen2VLPreprocessConfig, longSide int, run func(*mediaimage.PatchedImage) (backend.DevicePtr, error)) func(*mediaimage.ImageTensor) (backend.DevicePtr, error) {
	return func(img *mediaimage.ImageTensor) (backend.DevicePtr, error) {
		patched, err := mediaimage.PreprocessQwen2VL(resizeLongSide(img, longSide), p)
		if err != nil {
			return nil, err
		}
		return run(patched)
	}
}

// qwen4Eyes is the tower of a Qwen 4 checkpoint directory. All GGUF files of the model share it.
func qwen4Eyes(dir string) (*eyes, error) {
	c, err := LoadQwen3VLCheckpoint(dir)
	if err != nil {
		return nil, err
	}
	return &eyes{ // #nosec G101 -- token is the name of a special token
		width: c.Vision.OutHiddenDim, token: "<|image_pad|>", prompt: DEFAULT_IMAGE_PROMPT, sections: c.MRoPESections, positions: &c.Positions,
		layout: qwenLayout(c.Preprocess, DEFAULT_QWEN_4_LONG_SIDE),
		load: func(g *gpuer.Gpuer) (*tower[*mediaimage.File], error) {
			files, err := safetensors.ParseDir(dir)
			if err != nil {
				return nil, err
			}
			defer files.Close()
			w, err := LoadQwen3VLVisionWeights(g, c.Vision, files)
			if err != nil {
				return nil, err
			}
			enc := NewQwen3VLVisionEncoder(g, c.Vision, w)
			return &tower[*mediaimage.File]{encode: decoded(qwenEncode(c.Preprocess, DEFAULT_QWEN_4_LONG_SIDE, enc.Encode)), close: enc.Close}, nil
		},
	}, nil
}

// qwen25Source is where the tower of a Qwen2.5-VL model is: open reads its shape and gives access to its weights, sections is the split of the
// rotary frequencies the language model was trained with.
type qwen25Source struct {
	open     func() (io.Closer, *Qwen25VLVisionConfig, core.TensorFloat32Provider, error)
	sections func(mr *llm.ModelRunner) ([2]int, error)
}

// projectorQwen25 is the tower in an mmproj file; the split is in the GGUF file of the language model.
func projectorQwen25(path string) qwen25Source {
	return qwen25Source{
		open: func() (io.Closer, *Qwen25VLVisionConfig, core.TensorFloat32Provider, error) {
			return OpenQwen25VLMMProj(path)
		},
		sections: func(mr *llm.ModelRunner) ([2]int, error) {
			key := mr.Extractor.GetModelConfig().Architecture + ".rope.dimension_sections"
			if mr.Reader != nil {
				if s, ok := mr.Reader.GetMetadataUint32Slice(key); ok && len(s) >= 2 {
					return [2]int{int(s[0]), int(s[1])}, nil
				}
			}
			return [2]int{}, fmt.Errorf("the model has no %q", key)
		},
	}
}

// checkpointQwen25 is the tower in a Hugging Face checkpoint directory.
func checkpointQwen25(dir string) qwen25Source {
	return qwen25Source{
		open: func() (io.Closer, *Qwen25VLVisionConfig, core.TensorFloat32Provider, error) {
			cfg, err := LoadQwen25VLVisionConfigFromHF(dir)
			if err != nil {
				return nil, nil, nil, err
			}
			files, err := safetensors.ParseDir(dir)
			if err != nil {
				return nil, nil, nil, err
			}
			return files, cfg, files, nil
		},
		sections: func(*llm.ModelRunner) ([2]int, error) { return readMRoPESectionsFromHFConfig(dir) },
	}
}

// qwen25Eyes is the tower of Qwen2.5-VL and olmOCR-2.
func qwen25Eyes(source qwen25Source, mr *llm.ModelRunner) (*eyes, error) {
	file, cfg, _, err := source.open()
	if err != nil {
		return nil, err
	}
	_ = file.Close()
	sections, err := source.sections(mr)
	if err != nil {
		return nil, err
	}
	pre, positions := mediaimage.DefaultQwen2VLPreprocessConfig(), DefaultQwen25VLMRoPEConfig()
	pre.PatchSize, positions.ImageTokenID = cfg.PatchSize, mr.Tokenizer.LookupToken("<|image_pad|>")
	longSide := DEFAULT_OLM_OCR_2_LONG_SIDE
	if mr.ImageLongSide > 0 {
		longSide, pre.MaxPixels = mr.ImageLongSide, mr.ImageLongSide*mr.ImageLongSide
	}
	return &eyes{ // #nosec G101 -- token is the name of a special token
		width: cfg.OutHiddenDim, token: "<|image_pad|>", prompt: DEFAULT_OLM_OCR_2_PROMPT, sections: sections, positions: &positions,
		layout: qwenLayout(pre, longSide),
		load: func(g *gpuer.Gpuer) (*tower[*mediaimage.File], error) {
			file, cfg, provider, err := source.open()
			if err != nil {
				return nil, err
			}
			defer file.Close()
			w, err := LoadQwen25VLVisionWeights(g.Driver, g.Engine, cfg, provider)
			if err != nil {
				return nil, err
			}
			enc, err := NewQwen25VLVisionEncoder(g.Driver, g.Engine, nil, cfg, w)
			if err != nil {
				w.Close(g.Driver)
				return nil, err
			}
			return &tower[*mediaimage.File]{
				encode: decoded(qwenEncode(pre, longSide, enc.Encode)),
				close:  func() { enc.Close(); w.Close(g.Driver) },
			}, nil
		},
	}, nil
}

// gemma4Eyes is the vision tower of a Gemma 4 checkpoint, or of an mmproj file when mmprojPath is set.
func gemma4Eyes(checkpoint, mmprojPath string) (*eyes, error) {
	_, source, spec, err := gemma4VisionSource(checkpoint, mmprojPath)
	if err != nil {
		return nil, err
	}
	_ = source.Close()
	return &eyes{
		width: spec.LLMHiddenDim, token: "<|image|>", prompt: DEFAULT_IMAGE_PROMPT,
		layout: func(width, height int) (llm.MediaLayout, error) {
			h, w := gemma4ResizeTarget(height, width, spec.PatchSize, spec.MaxSoftTokens, spec.PoolingKernelSize)
			side := spec.PatchSize * spec.PoolingKernelSize
			return llm.MediaLayout{Open: "<|image>", Close: "<image|>", Rows: (h / side) * (w / side)}, nil
		},
		load: func(g *gpuer.Gpuer) (*tower[*mediaimage.File], error) {
			provider, source, spec, err := gemma4VisionSource(checkpoint, mmprojPath)
			if err != nil {
				return nil, err
			}
			defer source.Close()
			stream, err := g.Driver.CreateStream()
			if err != nil {
				return nil, err
			}
			enc, err := NewGemma4VisionEncoder(g.Driver, g.Engine, stream, provider, spec)
			if err != nil {
				_ = g.Driver.DestroyStream(stream)
				return nil, err
			}
			return &tower[*mediaimage.File]{
				encode: decoded(func(img *mediaimage.ImageTensor) (backend.DevicePtr, error) {
					patches, x, y, gridH, gridW := gemma4Patchify(img, enc.PatchSize, enc.MaxSoftTokens, enc.PoolingKernelSize)
					rows, _, err := enc.Forward(enc.gpuCtx(stream), patches, x, y, gridH, gridW)
					return rows, err
				}),
				close: func() { enc.Close(); _ = g.Driver.DestroyStream(stream) },
			}, nil
		},
	}, nil
}

// gemma4Ears is the audio tower of a Gemma 4 checkpoint, or of an mmproj file when mmprojPath is set. It hears the first 30 seconds of a clip.
func gemma4Ears(checkpoint, mmprojPath string) (*ears, error) {
	_, source, spec, err := gemma4AudioSource(checkpoint, mmprojPath)
	if err != nil {
		return nil, err
	}
	_ = source.Close()
	return &ears{
		width: spec.LLMHiddenDim, token: "<|audio|>", prompt: DEFAULT_AUDIO_PROMPT,
		layout: func(samples, sampleRate int) (llm.MediaLayout, error) {
			n := gemma4AudioRows(samples, sampleRate)
			if n == 0 {
				return llm.MediaLayout{}, fmt.Errorf("a clip of %d samples at %d Hz is too short", samples, sampleRate)
			}
			return llm.MediaLayout{Open: "<|audio>", Close: "<audio|>", Rows: n}, nil
		},
		load: func(g *gpuer.Gpuer) (*tower[*mediaaudio.Clip], error) {
			provider, source, spec, err := gemma4AudioSource(checkpoint, mmprojPath)
			if err != nil {
				return nil, err
			}
			defer source.Close()
			stream, err := g.Driver.CreateStream()
			if err != nil {
				return nil, err
			}
			enc, err := NewGemma4AudioEncoder(g.Driver, g.Engine, stream, provider, spec)
			if err != nil {
				_ = g.Driver.DestroyStream(stream)
				return nil, err
			}
			return &tower[*mediaaudio.Clip]{
				encode: func(clip *mediaaudio.Clip) (backend.DevicePtr, error) {
					rows, _, err := enc.Encode(clip.PCM, clip.SampleRate)
					return rows, err
				},
				close: func() { enc.Close(); _ = g.Driver.DestroyStream(stream) },
			}, nil
		},
	}, nil
}

// pixtralEyes is the tower of the Mistral models in an mmproj file.
func pixtralEyes(path string) (*eyes, error) {
	f, cfg, pre, err := openPixtral(path)
	if err != nil {
		return nil, err
	}
	_ = f.Close()
	return &eyes{
		width: cfg.OutHiddenDim, token: "[IMG]", prompt: DEFAULT_IMAGE_PROMPT,
		layout: func(width, height int) (llm.MediaLayout, error) {
			h, w, err := pre.Size(height, width)
			return llm.MediaLayout{Close: "[IMG_END]", Rows: pixtralRows(h/cfg.Patch, w/cfg.Patch, cfg.Merge)}, err
		},
		load: func(g *gpuer.Gpuer) (*tower[*mediaimage.File], error) {
			f, cfg, pre, err := openPixtral(path)
			if err != nil {
				return nil, err
			}
			defer f.Close()
			w, err := LoadPixtralVisionWeights(g, cfg, f.Reader())
			if err != nil {
				return nil, err
			}
			enc := NewPixtralVisionEncoder(g, cfg, w)
			return &tower[*mediaimage.File]{encode: decoded(func(img *mediaimage.ImageTensor) (backend.DevicePtr, error) {
				patched, err := pre.Preprocess(img)
				if err != nil {
					return nil, err
				}
				return enc.Encode(patched)
			}), close: enc.Close}, nil
		},
	}, nil
}

// openPixtral reads what an mmproj file says about a Pixtral tower and its images. The caller closes the file.
func openPixtral(path string) (_ *mmproj.File, cfg PixtralVisionConfig, pre mediaimage.PixtralPreprocessConfig, err error) {
	f, err := mmproj.Open(path)
	if err != nil {
		return nil, cfg, pre, err
	}
	merge, _ := f.Reader().GetMetadataUint32("clip.vision.spatial_merge_size")
	theta, _ := f.Reader().GetMetadataFloat32("clip.rope.freq_base")
	c := f.Config(mmproj.VISION)
	if c == nil {
		err = fmt.Errorf("no vision tower")
	} else {
		cfg, err = newPixtralVisionConfig(c, int(merge), theta)
	}
	if err != nil {
		_ = f.Close()
		return nil, cfg, pre, err
	}
	return f, cfg, mediaimage.PixtralPreprocessConfig{PatchSize: cfg.Patch, MergeSize: cfg.Merge, LongestEdge: c.ImageSize, Mean: c.ImageMean, Std: c.ImageStd}, nil
}

// idefics3Eyes is the tower of SmolVLM: the whole image as one square.
func idefics3Eyes(path string, c *mmproj.EncoderConfig, width int) (*eyes, error) {
	const side, rows = 512, 64
	if c.EmbeddingDim != 768 || c.BlockCount != 12 || c.PatchSize != 16 || c.ImageSize != side {
		return nil, fmt.Errorf("a SigLIP tower of width %d with %d layers, patches of %d and images of %d is not supported", c.EmbeddingDim, c.BlockCount, c.PatchSize, c.ImageSize)
	}
	return &eyes{
		width: width, token: "<image>", prompt: DEFAULT_IMAGE_PROMPT,
		layout: func(int, int) (llm.MediaLayout, error) {
			return llm.MediaLayout{Open: "<fake_token_around_image><global-img>", Close: "<fake_token_around_image>", Rows: rows}, nil
		},
		load: func(g *gpuer.Gpuer) (*tower[*mediaimage.File], error) {
			f, err := mmproj.Open(path)
			if err != nil {
				return nil, err
			}
			defer f.Close()
			pool := gkvcache.NewBufferPool(g.Driver)
			enc, err := NewSigLIPVisionEncoderWithProvider(g.Driver, g.Engine, nil, pool, f.Reader())
			if err != nil {
				return nil, err
			}
			proj, err := NewIdefics3ProjectorWithProvider(g.Driver, g.Engine, nil, pool, f.Reader())
			if err != nil {
				enc.Close()
				return nil, err
			}
			proj.OutDim = width
			ctx := core.GPUContext{Driver: g.Driver} // the rows go to the caller, not back to the pool
			return &tower[*mediaimage.File]{
				encode: decoded(func(img *mediaimage.ImageTensor) (backend.DevicePtr, error) {
					half := []float32{0.5, 0.5, 0.5}
					pixels := core.Float32ToBytes(mediaimage.Normalize(mediaimage.ResizeBilinear(img, side, side), half, half).Data)
					in, err := g.Driver.Alloc(int64(len(pixels)))
					if err != nil {
						return nil, err
					}
					defer func() { _ = g.Driver.Free(in) }()
					if err := g.Driver.MemcpyH2D(in, pixels); err != nil {
						return nil, err
					}
					features, err := enc.Forward(ctx, in, side, side)
					if err != nil {
						return nil, err
					}
					defer func() { _ = g.Driver.Free(features) }()
					return proj.Forward(ctx, features, side/c.PatchSize, side/c.PatchSize)
				}),
				close: func() { enc.Close(); proj.Close(); _ = pool.Clear() },
			}, nil
		},
	}, nil
}
