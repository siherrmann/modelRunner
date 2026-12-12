package vlm

import (
	"fmt"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

// Prompt assembly for Qwen2.5-VL / olmOCR-2-7B-1025.
//
// The vision block is a literal run of placeholder tokens:
//
//	<|vision_start|> <|image_pad|> x N <|vision_end|>
//
// where N is the image's POST-merge token count. Getting N wrong is the single
// most consequential mistake in this file, and it fails in a way that is easy to
// misread as a model problem: the encoder produces one embedding per merged
// patch, the graph splices those embeddings over the placeholder run, and
// ComputeMRoPEPositions walks the run to assign 2-D positions. If the run length
// and the grid disagree, embeddings land on the wrong tokens and the output is
// fluent nonsense rather than an error. Which is why N is taken from the
// PatchedImage the encoder will actually consume, never recomputed here.

// Qwen25VLSpecialTokens holds the vision-related token ids. Defaults are
// Qwen2.5-VL's; resolve them from the model's own vocabulary when available
// rather than trusting these, since a fine-tune may extend the vocabulary.
type Qwen25VLSpecialTokens struct {
	VisionStart int32 // <|vision_start|>
	VisionEnd   int32 // <|vision_end|>
	ImagePad    int32 // <|image_pad|>
	ImStart     int32 // <|im_start|>
	ImEnd       int32 // <|im_end|>
}

// TODO: add comment
func DefaultQwen25VLSpecialTokens() Qwen25VLSpecialTokens {
	return Qwen25VLSpecialTokens{
		VisionStart: 151652,
		VisionEnd:   151653,
		ImagePad:    151655,
		ImStart:     151644,
		ImEnd:       151645,
	}
}

// TODO: add comment
func VisionBlockTokens(img *mediaimage.PatchedImage, tok Qwen25VLSpecialTokens) ([]int32, error) {
	if img == nil {
		return nil, fmt.Errorf("VisionBlockTokens: nil image")
	}
	n := img.NumTokens()
	if n <= 0 {
		return nil, fmt.Errorf("VisionBlockTokens: image has no tokens (grid %dx%dx%d, merge %d)",
			img.GridT, img.GridH, img.GridW, img.MergeSize)
	}

	out := make([]int32, 0, n+2)
	out = append(out, tok.VisionStart)
	for i := 0; i < n; i++ {
		out = append(out, tok.ImagePad)
	}
	return append(out, tok.VisionEnd), nil
}

// TODO: add comment
func GridOf(img *mediaimage.PatchedImage) MRoPEImageGrid {
	if img == nil {
		return MRoPEImageGrid{}
	}
	return MRoPEImageGrid{GridT: img.GridT, GridH: img.GridH, GridW: img.GridW}
}

// TODO: add comment
func BuildQwen25VLPrompt(
	systemText, userText string,
	img *mediaimage.PatchedImage,
	tok Qwen25VLSpecialTokens,
	encode func(string) ([]int32, error),
) ([]int32, []MRoPEImageGrid, error) {
	if encode == nil {
		return nil, nil, fmt.Errorf("BuildQwen25VLPrompt: encode function is required")
	}

	emit := func(dst []int32, s string) ([]int32, error) {
		ids, err := encode(s)
		if err != nil {
			return nil, fmt.Errorf("BuildQwen25VLPrompt: tokenizing %q: %w", s, err)
		}
		return append(dst, ids...), nil
	}

	var out []int32
	var err error

	if systemText == "" {
		systemText = "You are a helpful assistant."
	}
	out = append(out, tok.ImStart)
	if out, err = emit(out, "system\n"+systemText); err != nil {
		return nil, nil, err
	}
	out = append(out, tok.ImEnd)
	if out, err = emit(out, "\n"); err != nil {
		return nil, nil, err
	}

	out = append(out, tok.ImStart)
	if out, err = emit(out, "user\n"); err != nil {
		return nil, nil, err
	}

	var grids []MRoPEImageGrid
	if img != nil {
		block, errB := VisionBlockTokens(img, tok)
		if errB != nil {
			return nil, nil, errB
		}
		out = append(out, block...)
		grids = append(grids, GridOf(img))
	}

	if out, err = emit(out, userText); err != nil {
		return nil, nil, err
	}
	out = append(out, tok.ImEnd)
	if out, err = emit(out, "\n"); err != nil {
		return nil, nil, err
	}

	out = append(out, tok.ImStart)
	if out, err = emit(out, "assistant\n"); err != nil {
		return nil, nil, err
	}

	return out, grids, nil
}
