package templates

import (
	"strings"

	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
)

// The characters that stand for the media in the text of a prompt: the k-th IMAGE_MARK is its k-th image, the k-th
// AUDIO_MARK its k-th clip.
const (
	IMAGE_MARK = "\uFFFC" // the object replacement character, which Unicode has for this
	AUDIO_MARK = "\uFFFB" // the end of an annotation, which no text needs
)

// Media are the images and clips the marks of a prompt stand for, each kind in the order of its marks.
type Media struct {
	Images []*image.File
	Audio  []*audio.Clip
}

// Empty reports whether there is neither an image nor a clip.
func (m Media) Empty() bool { return len(m.Images)+len(m.Audio) == 0 }

// unmark drops the marks a text has already: they would stand for media that are not there.
var unmark = strings.NewReplacer(IMAGE_MARK, "", AUDIO_MARK, "")

// MarkMedia puts a mark for every image and then for every clip in front of the text of its message and returns the
// media in the order of their marks.
func MarkMedia(messages []ChatMessage) ([]ChatMessage, Media) {
	out := make([]ChatMessage, len(messages))
	var media Media
	for i, m := range messages {
		media.Images, media.Audio = append(media.Images, m.Images...), append(media.Audio, m.Audio...)
		out[i] = ChatMessage{
			Role:    m.Role,
			Content: strings.Repeat(IMAGE_MARK, len(m.Images)) + strings.Repeat(AUDIO_MARK, len(m.Audio)) + unmark.Replace(m.Content),
		}
	}
	return out, media
}
