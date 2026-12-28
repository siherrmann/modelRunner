package llm

import (
	"context"
	"errors"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core"
	mediaaudio "github.com/siherrmann/modelrunner/core/media/audio"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/templates"
)

// The tokens of the toy vocabulary the media tests look for.
const (
	toyBOS, toyClip, toyPad, toyTurn, toyImage = int32(1), int32(2), int32(3), int32(5), int32(7)
)

// mediaRows are n rows of width dim whose values depend on seed.
func mediaRows(n, dim, seed int) []byte {
	rows := make([]float32, n*dim)
	for j := range rows {
		rows[j] = float32(j*seed%7 - 3)
	}
	return core.Float32ToBytes(rows)
}

// fakeSight gives every image as many rows as it is wide, with values that depend on its height. Its placeholder is
// the token "world" of the toy vocabulary.
type fakeSight struct {
	dim    int
	closed bool
	fail   error
}

func (s *fakeSight) Layout(width, height int) (MediaLayout, error) {
	if height == 0 {
		return MediaLayout{}, errors.New("no height")
	}
	return MediaLayout{Open: "<turn|>", Close: "[PAD]", Rows: width}, nil
}
func (s *fakeSight) Placeholder() (string, [2]int) { return "world", [2]int{} }
func (s *fakeSight) Prompt() string                { return "describe" }
func (s *fakeSight) Encode(images []*mediaimage.File) ([][]byte, error) {
	out := make([][]byte, len(images))
	for i, img := range images {
		out[i] = mediaRows(img.Width, s.dim, img.Height)
	}
	return out, s.fail
}
func (s *fakeSight) Positions([]int32, []MediaLayout, *RowVisual) error { return nil }
func (s *fakeSight) Close() error                                       { s.closed = true; return nil }

// fakeHearing gives every clip a row per sample, with values that depend on its rate.
type fakeHearing struct {
	dim    int
	closed bool
	fail   error
}

func (h *fakeHearing) Layout(samples, _ int) (MediaLayout, error) {
	if samples == 0 {
		return MediaLayout{}, errors.New("no sound")
	}
	return MediaLayout{Rows: samples}, nil
}
func (h *fakeHearing) Placeholder() string { return "</s>" }
func (h *fakeHearing) Prompt() string      { return "transcribe" }
func (h *fakeHearing) Encode(clips []*mediaaudio.Clip) ([][]byte, error) {
	out := make([][]byte, len(clips))
	for i, c := range clips {
		out[i] = mediaRows(len(c.PCM), h.dim, c.SampleRate)
	}
	return out, h.fail
}
func (h *fakeHearing) Close() error { h.closed = true; return nil }

// newSensingRunner is the random toy llama with eyes and ears; regions as RunnerOptions.KVCacheSeqs.
func newSensingRunner(t *testing.T, regions int) (*ModelRunner, *fakeSight, *fakeHearing) {
	t.Helper()
	mr := loadMultiLayer(t, writeMultiLayerLlamaGGUFSeeded(t, 2, 1), RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 64 << 20, KVCacheSeqs: regions})
	mr.Tokenizer.SetBOS(toyBOS) // the default is no token of the toy
	dim := int(mr.Extractor.GetModelConfig().EmbeddingDim)
	eyes, ears := &fakeSight{dim: dim}, &fakeHearing{dim: dim}
	mr.Sight, mr.Hearing = eyes, ears
	return mr, eyes, ears
}

func testImage(width, height int) *mediaimage.File {
	return &mediaimage.File{Width: width, Height: height}
}

func testClip(samples, rate int) *mediaaudio.Clip {
	return &mediaaudio.Clip{PCM: make([]float32, samples), SampleRate: rate}
}

func TestModelRunner_placeMedia(t *testing.T) {
	mr, _, _ := newSensingRunner(t, 0)
	const image, clip = templates.IMAGE_MARK, templates.AUDIO_MARK
	encode := func(t *testing.T, s string) []int32 {
		ids, err := mr.Tokenizer.Encode(s, false, true)
		require.NoError(t, err)
		return ids
	}
	t.Run("a prompt without media is only tokenised", func(t *testing.T) {
		got, err := mr.placeMedia("hello", templates.Media{})
		require.NoError(t, err)
		assert.Equal(t, append([]int32{toyBOS}, encode(t, "hello")...), got.tokens)
		assert.Empty(t, got.marks)
	})
	t.Run("every mark becomes the rows of its medium between the texts around them", func(t *testing.T) {
		media := templates.Media{Images: []*mediaimage.File{testImage(2, 1), testImage(3, 1)}, Audio: []*mediaaudio.Clip{testClip(2, 1)}}
		got, err := mr.placeMedia(image+"hello"+clip+image, media)
		require.NoError(t, err)
		want := append([]int32{toyBOS, toyTurn, toyImage, toyImage}, encode(t, "[PAD]hello")...)
		want = append(want, toyClip, toyClip, toyTurn, toyImage, toyImage, toyImage, toyPad)
		assert.Equal(t, want, got.tokens)
		assert.Equal(t, []rune(image+clip+image), got.marks)
		assert.Len(t, got.images, 2)
	})
	t.Run("a text that quotes a placeholder has no medium", func(t *testing.T) {
		got, err := mr.placeMedia("world"+image+"hello", templates.Media{Images: []*mediaimage.File{testImage(1, 1)}})
		require.NoError(t, err)
		n := 0
		for _, id := range got.tokens {
			if id == toyImage {
				n++
			}
		}
		assert.Equal(t, 1, n)
	})
	for name, c := range map[string]struct {
		prompt string
		media  templates.Media
		want   string
	}{
		"an image without a mark": {"hello", templates.Media{Images: []*mediaimage.File{testImage(1, 1)}}, "0 marks"},
		"a mark without an image": {image + image, templates.Media{Images: []*mediaimage.File{testImage(1, 1)}}, "2 marks"},
		"an image no tower takes": {image, templates.Media{Images: []*mediaimage.File{testImage(1, 0)}}, "medium 1: no height"},
		"a clip no tower takes":   {clip, templates.Media{Audio: []*mediaaudio.Clip{testClip(0, 1)}}, "medium 1: no sound"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := mr.placeMedia(c.prompt, c.media)
			assert.ErrorContains(t, err, c.want)
		})
	}
	t.Run("a model without senses", func(t *testing.T) {
		plain := &ModelRunner{Extractor: mr.Extractor, Tokenizer: mr.Tokenizer}
		_, err := plain.placeMedia(image, templates.Media{Images: []*mediaimage.File{testImage(1, 1)}})
		assert.ErrorContains(t, err, "cannot see images")
		_, err = plain.placeMedia(clip, templates.Media{Audio: []*mediaaudio.Clip{testClip(1, 1)}})
		assert.ErrorContains(t, err, "cannot hear audio")
	})
}

func TestModelRunner_perceive(t *testing.T) {
	ask := func(t *testing.T, mr *ModelRunner, rows ...Row) ([]string, BatchedStats) {
		t.Helper()
		var stats BatchedStats
		out, _, err := mr.CreateCompletion(context.Background(), rows, CompletionOptions{Config: text.SamplingConfig{TopP: 1}, MaxTokens: 12}, nil, &stats)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		return out, stats
	}
	row := func(images ...*mediaimage.File) Row { return Row{Prompt: "hello", Images: images} }
	t.Run("rows without media need nothing", func(t *testing.T) {
		extras := &BatchedExtras{ImageTokenID: -1}
		free, err := (&ModelRunner{}).perceive(make([]placedRow, 2), extras)
		require.NoError(t, err)
		free()
		assert.Equal(t, &BatchedExtras{ImageTokenID: -1}, extras)
	})
	t.Run("each row of a batch perceives its own media", func(t *testing.T) {
		mr, _, _ := newSensingRunner(t, 0)
		both := row(testImage(4, 9))
		both.Audio = []*mediaaudio.Clip{testClip(3, 5)}
		rows := []Row{row(), row(testImage(4, 1)), row(testImage(4, 9), testImage(5, 2)), row(testImage(4, 9)), both, {Prompt: "hello", Audio: both.Audio}}
		together, _ := ask(t, mr, rows...)
		for i, r := range rows {
			alone, _ := ask(t, mr, r)
			assert.Equal(t, alone[0], together[i], "row %d", i)
		}
		assert.NotEqual(t, together[1], together[3], "the picture changes the answer")
		assert.NotEqual(t, together[3], together[4], "the clip changes the answer")
	})
	t.Run("the prefix cache knows an image again and tells others apart", func(t *testing.T) {
		cached, _, _ := newSensingRunner(t, 1)
		plain, _, _ := newSensingRunner(t, 0)
		first, other := row(testImage(20, 1)), row(testImage(20, 3))
		for i, c := range []struct {
			row      Row
			from, to int // tokens that may come from the cache
		}{{first, 0, 0}, {first, 20, 100}, {other, 0, 19}} {
			got, stats := ask(t, cached, c.row)
			want, _ := ask(t, plain, c.row)
			assert.Equal(t, want, got, "call %d", i)
			assert.GreaterOrEqual(t, stats.CachedTokens, c.from, "call %d", i)
			assert.LessOrEqual(t, stats.CachedTokens, c.to, "call %d", i)
		}
	})
	t.Run("a tower that fails", func(t *testing.T) {
		mr, eyes, ears := newSensingRunner(t, 0)
		eyes.fail, ears.fail = errors.New("no memory"), errors.New("no memory")
		_, _, err := mr.CreateCompletion(context.Background(), []Row{row(testImage(1, 1))}, CompletionOptions{}, nil, nil)
		assert.ErrorContains(t, err, "images: no memory")
		_, _, err = mr.CreateCompletion(context.Background(), []Row{{Prompt: "hello", Audio: []*mediaaudio.Clip{testClip(1, 1)}}}, CompletionOptions{}, nil, nil)
		assert.ErrorContains(t, err, "audio: no memory")
	})
	t.Run("closing the model closes the towers", func(t *testing.T) {
		mr, eyes, ears := newSensingRunner(t, 0)
		require.NoError(t, mr.Close())
		assert.True(t, eyes.closed)
		assert.True(t, ears.closed)
	})
}
