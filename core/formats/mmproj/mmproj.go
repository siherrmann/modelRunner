// Package mmproj reads llama.cpp-style "mmproj" GGUF files: the companion
// checkpoints that carry a multimodal model's vision (and sometimes audio)
// tower, separate from the text decoder's own GGUF.
//
// The point of this package is that everything here is architecture-neutral.
// An mmproj file always has the same outer shape regardless of which model
// it belongs to:
//
//   - general.architecture == "clip" (and/or general.type == "mmproj"),
//   - a clip.has_vision_encoder / clip.has_audio_encoder pair of flags,
//   - a block of clip.vision.* / clip.audio.* dimension metadata,
//   - tensors under a "v." (vision), "a." (audio) and "mm." (projector)
//     prefix, with per-block tensors at "<prefix>blk.<N>.<field>".
//
// What differs per architecture is only which tensor plays which role, and
// occasionally how one is laid out. That difference is expressed as a
// declarative Mapping (see provider.go), so an existing vision-tower loader
// written against a HuggingFace safetensors checkpoint can be pointed at an
// mmproj GGUF without being rewritten -- it keeps asking for the HF tensor
// names it already knows, and Provider answers them.
//
// Provenance: every metadata key and tensor-name convention below was read
// off real mmproj files rather than assumed -- ggml-org/gemma-4-E4B-it-GGUF's
// mmproj-gemma-4-E4B-it-BF16.gguf (projector gemma4v, plus a gemma4a audio
// tower in the same file) and the SmolVLM-256M / olmOCR-2-7B mmproj files
// this repo already had cached. The two generations of llama.cpp spell the
// projector type differently (see projectorTypeKeys), which is exactly the
// kind of drift a single shared reader should absorb once instead of each
// tower rediscovering it.
package mmproj

import (
	"fmt"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

const (
	VISION Modality = "vision" // TODO: add info
	AUDIO  Modality = "audio"  // TODO: add info
)

// Modality identifies one of the two encoder towers an mmproj file can hold.
type Modality string

// TODO: add comment
func (m Modality) tensorPrefix() string {
	if m == AUDIO {
		return "a."
	}
	return "v."
}

// EncoderConfig is the architecture-neutral dimension block llama.cpp
// writes for one tower. Fields that a given file simply does not carry are
// left zero -- callers that need them (Gemma 4's pooling kernel size and
// vision RoPE theta, for instance, which no mmproj file records) supply
// them from the architecture's own constants rather than reading a zero and
// silently running a degenerate configuration.
type EncoderConfig struct {
	// ProjectorType is the value of clip.<modality>.projector_type, or of
	// the older flat clip.projector_type -- e.g. "gemma4v", "gemma4a",
	// "qwen2.5vl_merger", "idefics3".
	ProjectorType string

	EmbeddingDim   int // clip.<m>.embedding_length
	BlockCount     int // clip.<m>.block_count
	HeadCount      int // clip.<m>.attention.head_count
	FeedForwardDim int // clip.<m>.feed_forward_length
	ProjectionDim  int // clip.<m>.projection_dim -- the LLM hidden width this tower projects into
	LayerNormEps   float32

	// Vision-only.
	PatchSize int       // clip.vision.patch_size
	ImageSize int       // clip.vision.image_size
	ImageMean []float32 // clip.vision.image_mean
	ImageStd  []float32 // clip.vision.image_std

	// Audio-only.
	NumMelBins int // clip.audio.num_mel_bins
}

// TODO: add comment
func (c *EncoderConfig) HeadDim() int {
	if c == nil || c.HeadCount == 0 {
		return 0
	}
	return c.EmbeddingDim / c.HeadCount
}

// File is an opened mmproj GGUF.
type File struct {
	Path   string
	Vision *EncoderConfig // nil when the file carries no vision tower
	Audio  *EncoderConfig // nil when the file carries no audio tower

	r *gguf.Reader
}

// TODO: add comment
func IsMMProj(r *gguf.Reader) bool {
	if r == nil {
		return false
	}
	if t, ok := r.GetMetadataString("general.type"); ok && strings.EqualFold(t, "mmproj") {
		return true
	}
	if a, ok := r.GetMetadataString("general.architecture"); ok && strings.EqualFold(a, "clip") {
		return true
	}
	hasVision, _ := r.GetMetadataBool("clip.has_vision_encoder")
	hasAudio, _ := r.GetMetadataBool("clip.has_audio_encoder")
	return hasVision || hasAudio
}

// TODO: add comment
func Open(path string) (*File, error) {
	r, err := gguf.ParseFileWithDirectDisk(path, false)
	if err != nil {
		return nil, fmt.Errorf("mmproj.Open %q: %w", path, err)
	}
	f, err := NewFile(path, r)
	if err != nil {
		_ = r.Close()
		return nil, err
	}
	return f, nil
}

// TODO: add comment
func NewFile(path string, r *gguf.Reader) (*File, error) {
	if r == nil {
		return nil, fmt.Errorf("mmproj.NewFile %q: nil reader", path)
	}
	if !IsMMProj(r) {
		arch, _ := r.GetMetadataString("general.architecture")
		return nil, fmt.Errorf("mmproj.NewFile %q: not an mmproj/clip GGUF (general.architecture=%q, no clip.has_*_encoder flag) -- is this the text model's own GGUF?", path, arch)
	}

	f := &File{Path: path, r: r}
	if has, _ := r.GetMetadataBool("clip.has_vision_encoder"); has {
		f.Vision = readEncoderConfig(r, VISION)
	}
	if has, _ := r.GetMetadataBool("clip.has_audio_encoder"); has {
		f.Audio = readEncoderConfig(r, AUDIO)
	}
	if f.Vision == nil && f.Audio == nil {
		return nil, fmt.Errorf("mmproj.NewFile %q: clip GGUF declares neither a vision nor an audio encoder", path)
	}
	return f, nil
}

// TODO: add comment
func projectorTypeKeys(m Modality) []string {
	return []string{
		fmt.Sprintf("clip.%s.projector_type", m),
		"clip.projector_type",
	}
}

func readEncoderConfig(r *gguf.Reader, m Modality) *EncoderConfig {
	key := func(suffix string) string { return fmt.Sprintf("clip.%s.%s", m, suffix) }
	u32 := func(suffix string) int {
		if v, ok := r.GetMetadataUint32(key(suffix)); ok {
			return int(v)
		}
		return 0
	}

	c := &EncoderConfig{
		EmbeddingDim:   u32("embedding_length"),
		BlockCount:     u32("block_count"),
		HeadCount:      u32("attention.head_count"),
		FeedForwardDim: u32("feed_forward_length"),
		ProjectionDim:  u32("projection_dim"),
	}
	for _, k := range projectorTypeKeys(m) {
		if v, ok := r.GetMetadataString(k); ok && v != "" {
			c.ProjectorType = v
			break
		}
	}
	if eps, ok := r.GetMetadataFloat32(key("attention.layer_norm_epsilon")); ok {
		c.LayerNormEps = eps
	}

	switch m {
	case VISION:
		c.PatchSize = u32("patch_size")
		c.ImageSize = u32("image_size")
		if v, ok := r.GetMetadataFloat32Slice(key("image_mean")); ok {
			c.ImageMean = v
		}
		if v, ok := r.GetMetadataFloat32Slice(key("image_std")); ok {
			c.ImageStd = v
		}
	case AUDIO:
		c.NumMelBins = u32("num_mel_bins")
	}
	return c
}

// TODO: add comment
func (f *File) Config(m Modality) *EncoderConfig {
	if f == nil {
		return nil
	}
	if m == AUDIO {
		return f.Audio
	}
	return f.Vision
}

// TODO: add comment
func (f *File) Reader() *gguf.Reader { return f.r }

// TODO: add comment
func (f *File) TensorDims(name string) ([]uint64, bool) {
	if f == nil || f.r == nil {
		return nil, false
	}
	ti, ok := f.r.Tensors()[name]
	if !ok {
		return nil, false
	}
	return ti.Dims, true
}

// TODO: add comment
func (f *File) BlockCount(m Modality) int {
	if f == nil || f.r == nil {
		return 0
	}
	prefix := m.tensorPrefix() + "blk."
	highest := -1
	for _, n := range f.r.TensorNames() {
		if !strings.HasPrefix(n, prefix) {
			continue
		}
		rest := n[len(prefix):]
		dot := strings.IndexByte(rest, '.')
		if dot <= 0 {
			continue
		}
		var idx int
		if _, err := fmt.Sscanf(rest[:dot], "%d", &idx); err != nil {
			continue
		}
		if idx > highest {
			highest = idx
		}
	}
	return highest + 1
}

// TODO: add comment
func (f *File) ReleasePageCache() error {
	if f == nil || f.r == nil {
		return nil
	}
	return f.r.ReleasePageCache()
}

// TODO: add comment
func (f *File) Close() error {
	if f == nil || f.r == nil {
		return nil
	}
	return f.r.Close()
}
