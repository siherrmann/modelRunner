package llm

import (
	"fmt"
	"strings"

	"github.com/siherrmann/gpuer/backend"

	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/templates"
)

// Sight is how a model sees images: a vision tower that turns an image into rows which take the place of token
// embeddings, and what the model expects around them. Package vlm has one for every family; ModelRunner.Sight is nil
// for a model that cannot see.
type Sight interface {
	// Layout says how an image of this size enters the prompt.
	Layout(width, height int) (MediaLayout, error)
	// Placeholder is the token the rows of an image take the place of, and the split of the rotary frequencies
	// (BatchedExtras.MRoPESections; zero for a model that numbers the rows of an image like text).
	Placeholder() (token string, sections [2]int)
	// Prompt is the instruction for an image that comes without one.
	Prompt() string
	// Encode returns the rows of every image as [Rows, width of the model] fp32 values.
	Encode(images []*mediaimage.File) ([][]byte, error)
	// Positions gives the tokens of a prompt their place on the three axes. A model without them leaves visual as it
	// is.
	Positions(prompt []int32, images []MediaLayout, visual *RowVisual) error
	// Close releases what the sight holds.
	Close() error
}

// Hearing is how a model hears recordings, like Sight; ModelRunner.Hearing is nil for a model that cannot hear.
type Hearing interface {
	// Layout says how a clip of so many samples enters the prompt.
	Layout(samples, sampleRate int) (MediaLayout, error)
	// Placeholder is the token the rows of a clip take the place of.
	Placeholder() string
	// Prompt is the instruction for a clip that comes without one.
	Prompt() string
	// Encode returns the rows of every clip as [Rows, width of the model] fp32 values.
	Encode(clips []*mediaaudio.Clip) ([][]byte, error)
	// Close releases what the hearing holds.
	Close() error
}

// MediaLayout is the place of one image or clip in a prompt.
type MediaLayout struct {
	Open, Close string // the text around the rows
	Rows        int
	GridT       int // patches along time, height and width, for models with three-axis positions
	GridH       int
	GridW       int
}

// placedRow is the prompt of a row as the decoder takes it.
type placedRow struct {
	tokens []int32
	media  templates.Media
	marks  []rune        // the mark of every medium, in the order of the prompt
	images []MediaLayout // of media.Images
}

// placeMedia turns a formatted prompt into tokens, every mark in it into the rows of its medium.
func (mr *ModelRunner) placeMedia(prompt string, media templates.Media) (placedRow, error) {
	out := placedRow{media: media}
	if media.Empty() {
		var err error
		out.tokens, err = mr.Tokenizer.Encode(prompt, true, true)
		return out, err
	}
	const marks = templates.IMAGE_MARK + templates.AUDIO_MARK
	pads := map[rune]int32{}
	for mark, n := range map[string]int{templates.IMAGE_MARK: len(media.Images), templates.AUDIO_MARK: len(media.Audio)} {
		if found := strings.Count(prompt, mark); found != n {
			return out, fmt.Errorf("the prompt has %d marks %q for %d media", found, mark, n)
		}
	}
	if len(media.Images) > 0 {
		if mr.Sight == nil {
			return out, fmt.Errorf("this model cannot see images")
		}
		token, _ := mr.Sight.Placeholder()
		pads[[]rune(templates.IMAGE_MARK)[0]] = mr.Tokenizer.LookupToken(token)
		prompt = strings.ReplaceAll(prompt, token, "") // a text that quotes the token has no image
	}
	if len(media.Audio) > 0 {
		if mr.Hearing == nil {
			return out, fmt.Errorf("this model cannot hear audio")
		}
		token := mr.Hearing.Placeholder()
		pads[[]rune(templates.AUDIO_MARK)[0]] = mr.Tokenizer.LookupToken(token)
		prompt = strings.ReplaceAll(prompt, token, "")
	}

	encode := func(text string, bos bool) error {
		if text == "" && !bos {
			return nil
		}
		ids, err := mr.Tokenizer.Encode(text, bos, true)
		out.tokens = append(out.tokens, ids...)
		return err
	}
	before, clips := "", 0
	for first := true; ; first = false {
		at := strings.IndexAny(prompt, marks)
		if at < 0 {
			return out, encode(before+prompt, first)
		}
		text, mark := before+prompt[:at], []rune(prompt[at:])[0]
		prompt = prompt[at+len(string(mark)):]
		var layout MediaLayout
		var err error
		if string(mark) == templates.IMAGE_MARK {
			img := media.Images[len(out.images)]
			layout, err = mr.Sight.Layout(img.Width, img.Height)
			out.images = append(out.images, layout)
		} else {
			clip := media.Audio[clips]
			layout, err = mr.Hearing.Layout(len(clip.PCM), clip.SampleRate)
			clips++
		}
		if err != nil {
			return out, fmt.Errorf("medium %d: %w", len(out.marks)+1, err)
		}
		out.marks = append(out.marks, mark)
		if err := encode(text+layout.Open, first); err != nil {
			return out, err
		}
		for range layout.Rows {
			out.tokens = append(out.tokens, pads[mark])
		}
		before = layout.Close
	}
}

// perceive encodes the media of the rows of a batch and tells extras about them. free releases their embeddings.
func (mr *ModelRunner) perceive(rows []placedRow, extras *BatchedExtras) (free func(), err error) {
	var media templates.Media
	for _, r := range rows {
		media.Images, media.Audio = append(media.Images, r.media.Images...), append(media.Audio, r.media.Audio...)
	}
	if media.Empty() {
		return func() {}, nil
	}
	var owned []backend.DevicePtr
	free = func() {
		for _, p := range owned {
			_ = mr.Gpuer.Driver.Free(p)
		}
	}
	defer func() {
		if err != nil {
			free()
			free = func() {}
		}
	}()

	mr.residencyMu.RLock() // the towers work on the same device as a promotion of layers
	defer mr.residencyMu.RUnlock()
	var seen, heard [][]byte
	if len(media.Images) > 0 {
		if seen, err = mr.Sight.Encode(media.Images); err != nil {
			return free, fmt.Errorf("images: %w", err)
		}
		token, sections := mr.Sight.Placeholder()
		extras.ImageTokenID, extras.MRoPESections = mr.Tokenizer.LookupToken(token), sections
	}
	if len(media.Audio) > 0 {
		if heard, err = mr.Hearing.Encode(media.Audio); err != nil {
			return free, fmt.Errorf("audio: %w", err)
		}
		extras.MediaTokenIDs = []int32{mr.Tokenizer.LookupToken(mr.Hearing.Placeholder())}
	}
	if pad := mr.Tokenizer.LookupToken("<pad>"); pad >= 0 && mr.pleEmbedder != nil {
		extras.PLETokenIdentityPadID = &pad
	}

	extras.RowVisual = make([]RowVisual, len(rows))
	width := int(mr.Extractor.GetModelConfig().EmbeddingDim) * 4
	for i, r := range rows {
		var data []byte
		for _, mark := range r.marks {
			from := &seen
			if string(mark) == templates.AUDIO_MARK {
				from = &heard
			}
			data, *from = append(data, (*from)[0]...), (*from)[1:]
		}
		if len(data) == 0 {
			continue
		}
		visual := &extras.RowVisual[i]
		visual.NumTokens = len(data) / width
		if visual.Embeds, err = mr.Gpuer.Driver.Alloc(int64(len(data))); err != nil {
			return free, fmt.Errorf("media of row %d: allocating %d bytes: %w", i, len(data), err)
		}
		owned = append(owned, visual.Embeds)
		if err = mr.Gpuer.Driver.MemcpyH2D(visual.Embeds, data); err != nil {
			return free, fmt.Errorf("media of row %d: %w", i, err)
		}
		if len(r.images) > 0 {
			if err = mr.Sight.Positions(r.tokens, r.images, visual); err != nil {
				return free, fmt.Errorf("media of row %d: %w", i, err)
			}
		}
	}
	return free, nil
}
