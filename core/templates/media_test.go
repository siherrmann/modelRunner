package templates

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
)

func TestMedia_Empty(t *testing.T) {
	for name, c := range map[string]struct {
		media Media
		want  bool
	}{
		"nothing": {Media{}, true},
		"image":   {Media{Images: []*image.File{{}}}, false},
		"clip":    {Media{Audio: []*audio.Clip{{}}}, false},
	} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, c.want, c.media.Empty()) })
	}
}

func TestMarkMedia(t *testing.T) {
	a, b, c := &image.File{Width: 1}, &image.File{Width: 2}, &image.File{Width: 3}
	clip := &audio.Clip{SampleRate: 1}
	t.Run("a mark for each, in order", func(t *testing.T) {
		in := []ChatMessage{
			{Role: "user", Content: "compare", Images: []*image.File{a, b}, Audio: []*audio.Clip{clip}},
			{Role: "assistant", Content: "ok"},
			{Role: "user", Content: "and", Images: []*image.File{c}},
		}
		out, media := MarkMedia(in)
		assert.Equal(t, []ChatMessage{
			{Role: "user", Content: IMAGE_MARK + IMAGE_MARK + AUDIO_MARK + "compare"},
			{Role: "assistant", Content: "ok"},
			{Role: "user", Content: IMAGE_MARK + "and"},
		}, out)
		assert.Equal(t, Media{Images: []*image.File{a, b, c}, Audio: []*audio.Clip{clip}}, media)
		assert.Len(t, in[0].Images, 2, "the caller's messages stay as they are")
	})
	t.Run("a mark in a text stands for nothing", func(t *testing.T) {
		out, media := MarkMedia([]ChatMessage{{Role: "user", Content: "a" + IMAGE_MARK + "b" + AUDIO_MARK}})
		assert.Equal(t, "ab", out[0].Content)
		assert.True(t, media.Empty())
	})
}
