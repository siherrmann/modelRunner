package embed

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
)

// embedderHarness is a gemma2Embedder on the CPU platform. The caller owns
// Close (the embedder is not closed automatically).
type embedderHarness struct {
	g *gpuer.Gpuer
	e *gemma2Embedder
}

func newEmbedderHarness(t *testing.T, o synthOpts) *embedderHarness {
	t.Helper()
	g := newCPUGpuer(t)
	e, err := newGemma2Embedder(g, synthGemma2Dir(t, o))
	require.NoError(t, err)
	return &embedderHarness{g: g, e: e}
}

// full opens an embedder with vision and audio towers and closes it at test end.
func newFullEmbedder(t *testing.T) *embedderHarness {
	t.Helper()
	h := newEmbedderHarness(t, synthOpts{Vision: true, Audio: true})
	t.Cleanup(h.e.Close)
	return h
}

func TestDocumentPrefix(t *testing.T) {
	tests := []struct{ name, title, want string }{
		{"empty title becomes none", "", "title: none | text: "},
		{"plain title", "Go", "title: Go | text: "},
		{"title with spaces and pipes", "a | b c", "title: a | b c | text: "},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, DocumentPrefix(tc.title))
		})
	}

	t.Run("empty title equals the PrefixDocument constant", func(t *testing.T) {
		assert.Equal(t, PrefixDocument, DocumentPrefix(""))
	})
}

func TestNewGemma2Embedder(t *testing.T) {
	t.Run("opens checkpoint, tokenizer and text tower", func(t *testing.T) {
		h := newEmbedderHarness(t, synthOpts{})
		defer h.e.Close()
		assert.NotNil(t, h.e.ck)
		assert.NotNil(t, h.e.tok)
		assert.NotNil(t, h.e.txt)
		assert.NotNil(t, h.e.stream)
		assert.Nil(t, h.e.vision, "vision tower loads lazily")
		assert.Nil(t, h.e.audio, "audio tower loads lazily")
	})

	t.Run("missing checkpoint directory errors", func(t *testing.T) {
		g := newCPUGpuer(t)
		_, err := newGemma2Embedder(g, filepath.Join(t.TempDir(), "nope"))
		assert.Error(t, err)
	})

	t.Run("missing tokenizer.json errors", func(t *testing.T) {
		dir := synthGemma2Dir(t, synthOpts{})
		require.NoError(t, os.Remove(filepath.Join(dir, "tokenizer.json")))
		g := newCPUGpuer(t)
		_, err := newGemma2Embedder(g, dir)
		assert.ErrorContains(t, err, "load tokenizer")
	})

	t.Run("incomplete text tower errors", func(t *testing.T) {
		dir := synthGemma2Dir(t, synthOpts{Drop: []string{"language_model.norm.weight"}})
		g := newCPUGpuer(t)
		_, err := newGemma2Embedder(g, dir)
		assert.ErrorContains(t, err, "language_model.norm.weight")
	})
}

func TestGemma2Embedder_Close(t *testing.T) {
	t.Run("closes a text-only embedder", func(t *testing.T) {
		h := newEmbedderHarness(t, synthOpts{})
		assert.NotPanics(t, h.e.Close)
	})

	t.Run("closes lazily loaded media towers", func(t *testing.T) {
		h := newEmbedderHarness(t, synthOpts{Vision: true, Audio: true})
		_, err := h.e.visionTower()
		require.NoError(t, err)
		_, err = h.e.audioTower()
		require.NoError(t, err)
		assert.NotPanics(t, h.e.Close)
		assert.Nil(t, h.e.vision.enc, "vision tower was closed")
		assert.Nil(t, h.e.audio.enc, "audio tower was closed")
	})
}

func TestGemma2Embedder_visionTower(t *testing.T) {
	t.Run("loads lazily and caches the tower", func(t *testing.T) {
		h := newFullEmbedder(t)
		require.Nil(t, h.e.vision)
		v1, err := h.e.visionTower()
		require.NoError(t, err)
		require.NotNil(t, v1)
		v2, err := h.e.visionTower()
		require.NoError(t, err)
		assert.Same(t, v1, v2)
	})

	t.Run("checkpoint without a vision tower errors", func(t *testing.T) {
		h := newEmbedderHarness(t, synthOpts{})
		defer h.e.Close()
		v, err := h.e.visionTower()
		assert.ErrorContains(t, err, "no vision tower")
		assert.Nil(t, v)
	})

	t.Run("tower construction errors are returned and not cached", func(t *testing.T) {
		h := newEmbedderHarness(t, synthOpts{Vision: true, Drop: []string{"embed_vision.embedding_projection.weight"}})
		defer h.e.Close()
		v, err := h.e.visionTower()
		assert.Error(t, err)
		assert.Nil(t, v)
		assert.Nil(t, h.e.vision)
	})
}

func TestGemma2Embedder_audioTower(t *testing.T) {
	t.Run("loads lazily and caches the tower", func(t *testing.T) {
		h := newFullEmbedder(t)
		require.Nil(t, h.e.audio)
		a1, err := h.e.audioTower()
		require.NoError(t, err)
		require.NotNil(t, a1)
		a2, err := h.e.audioTower()
		require.NoError(t, err)
		assert.Same(t, a1, a2)
	})

	t.Run("checkpoint without an audio tower errors", func(t *testing.T) {
		h := newEmbedderHarness(t, synthOpts{})
		defer h.e.Close()
		a, err := h.e.audioTower()
		assert.ErrorContains(t, err, "no audio tower")
		assert.Nil(t, a)
	})

	t.Run("tower construction errors are returned and not cached", func(t *testing.T) {
		h := newEmbedderHarness(t, synthOpts{Audio: true, Drop: []string{"audio_tower.output_proj.bias"}})
		defer h.e.Close()
		a, err := h.e.audioTower()
		assert.Error(t, err)
		assert.Nil(t, a)
		assert.Nil(t, h.e.audio)
	})
}

func TestGemma2Embedder_buildIDs(t *testing.T) {
	h := newFullEmbedder(t)
	img := synthImage(3, 8, 8) // 4 soft tokens
	pcm := synthPCM(8000)      // 13 soft tokens

	repeat := func(id int32, n int) []int32 {
		out := make([]int32, n)
		for i := range out {
			out[i] = id
		}
		return out
	}
	cat := func(parts ...[]int32) []int32 {
		var out []int32
		for _, p := range parts {
			out = append(out, p...)
		}
		return out
	}

	t.Run("plain text is wrapped in BOS and EOS", func(t *testing.T) {
		ids, spans, err := h.e.buildIDs(EmbedItem{Text: "a"})
		require.NoError(t, err)
		assert.Equal(t, []int32{synthBOSID, 9, synthEOSID}, ids)
		assert.Empty(t, spans)
	})

	t.Run("text is tokenized without a dummy-space prefix", func(t *testing.T) {
		ids, _, err := h.e.buildIDs(EmbedItem{Text: "hello world"})
		require.NoError(t, err)
		// h e l l o <space> w o r l d, with the space as the piece marker
		assert.Equal(t, []int32{synthBOSID, 14, 13, 15, 15, 16, 22, 17, 16, 18, 15, 12, synthEOSID}, ids)
	})

	t.Run("empty item is just BOS and EOS", func(t *testing.T) {
		ids, spans, err := h.e.buildIDs(EmbedItem{})
		require.NoError(t, err)
		assert.Equal(t, []int32{synthBOSID, synthEOSID}, ids)
		assert.Empty(t, spans)
	})

	t.Run("image placeholder expands to boi, soft tokens, eoi", func(t *testing.T) {
		ids, spans, err := h.e.buildIDs(EmbedItem{Text: "a <|image|> b", Images: []*image.ImageTensor{img}})
		require.NoError(t, err)
		want := cat([]int32{synthBOSID, 9, 22, synthBOIID}, repeat(synthImageID, 4),
			[]int32{synthEOIID, 22, 10, synthEOSID})
		assert.Equal(t, want, ids)
		require.Len(t, spans, 1)
		assert.Equal(t, mediaSpan{audio: false, index: 0, start: 4, n: 4}, spans[0])
		assert.Equal(t, int32(synthImageID), ids[spans[0].start])
		assert.Equal(t, int32(synthImageID), ids[spans[0].start+spans[0].n-1])
	})

	t.Run("image without a placeholder is appended after the text", func(t *testing.T) {
		withHolder, _, err := h.e.buildIDs(EmbedItem{Text: "a <|image|>", Images: []*image.ImageTensor{img}})
		require.NoError(t, err)
		appended, spans, err := h.e.buildIDs(EmbedItem{Text: "a", Images: []*image.ImageTensor{img}})
		require.NoError(t, err)
		assert.Equal(t, withHolder, appended)
		require.Len(t, spans, 1)
	})

	t.Run("media-only items have no text pieces", func(t *testing.T) {
		ids, spans, err := h.e.buildIDs(EmbedItem{Images: []*image.ImageTensor{img}})
		require.NoError(t, err)
		want := cat([]int32{synthBOSID, synthBOIID}, repeat(synthImageID, 4), []int32{synthEOIID, synthEOSID})
		assert.Equal(t, want, ids)
		require.Len(t, spans, 1)
	})

	t.Run("audio placeholder expands to boa, soft tokens, eoa", func(t *testing.T) {
		ids, spans, err := h.e.buildIDs(EmbedItem{Audio: [][]float32{pcm}})
		require.NoError(t, err)
		want := cat([]int32{synthBOSID, synthBOAID}, repeat(synthAudioID, 13), []int32{synthEOAID, synthEOSID})
		assert.Equal(t, want, ids)
		require.Len(t, spans, 1)
		assert.Equal(t, mediaSpan{audio: true, index: 0, start: 2, n: 13}, spans[0])
	})

	t.Run("audio sample rate scales the reserved token count", func(t *testing.T) {
		// 8000 samples at 8 kHz are one second of audio (16000 samples after
		// resampling), i.e. 25 soft tokens instead of 13
		ids, spans, err := h.e.buildIDs(EmbedItem{Audio: [][]float32{pcm}, AudioSampleRate: 8000})
		require.NoError(t, err)
		require.Len(t, spans, 1)
		assert.Equal(t, 25, spans[0].n)
		assert.Len(t, ids, 2+25+2)
	})

	t.Run("explicit 16 kHz equals the default", func(t *testing.T) {
		a, _, err := h.e.buildIDs(EmbedItem{Audio: [][]float32{pcm}})
		require.NoError(t, err)
		b, _, err := h.e.buildIDs(EmbedItem{Audio: [][]float32{pcm}, AudioSampleRate: 16000})
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("mixed media keep placeholder order and per-kind indexes", func(t *testing.T) {
		ids, spans, err := h.e.buildIDs(EmbedItem{
			Text:   "<|audio|> a <|image|> b <|image|>",
			Images: []*image.ImageTensor{img, img},
			Audio:  [][]float32{pcm},
		})
		require.NoError(t, err)
		require.Len(t, spans, 3)
		assert.True(t, spans[0].audio)
		assert.Equal(t, 0, spans[0].index)
		assert.False(t, spans[1].audio)
		assert.Equal(t, 0, spans[1].index)
		assert.False(t, spans[2].audio)
		assert.Equal(t, 1, spans[2].index)
		for i, s := range spans {
			want := int32(synthImageID)
			if s.audio {
				want = synthAudioID
			}
			for k := 0; k < s.n; k++ {
				require.Equal(t, want, ids[s.start+k], "span %d token %d", i, k)
			}
			if i > 0 {
				assert.GreaterOrEqual(t, s.start, spans[i-1].start+spans[i-1].n)
			}
		}
		assert.Equal(t, int32(synthBOSID), ids[0])
		assert.Equal(t, int32(synthEOSID), ids[len(ids)-1])
	})

	t.Run("more image placeholders than images errors", func(t *testing.T) {
		_, _, err := h.e.buildIDs(EmbedItem{Text: "<|image|> <|image|>", Images: []*image.ImageTensor{img}})
		assert.ErrorContains(t, err, "more <|image|> placeholders than images")
	})

	t.Run("more audio placeholders than clips errors", func(t *testing.T) {
		_, _, err := h.e.buildIDs(EmbedItem{Text: "<|audio|>"})
		assert.ErrorContains(t, err, "more <|audio|> placeholders than audio clips")
	})

	t.Run("video placeholders are rejected", func(t *testing.T) {
		_, _, err := h.e.buildIDs(EmbedItem{Text: "a <|video|> b"})
		assert.ErrorContains(t, err, "video")
	})

	t.Run("images need a vision tower", func(t *testing.T) {
		textOnly := newEmbedderHarness(t, synthOpts{})
		defer textOnly.e.Close()
		_, _, err := textOnly.e.buildIDs(EmbedItem{Images: []*image.ImageTensor{img}})
		assert.ErrorContains(t, err, "no vision tower")
	})

	t.Run("audio needs an audio tower", func(t *testing.T) {
		textOnly := newEmbedderHarness(t, synthOpts{})
		defer textOnly.e.Close()
		_, _, err := textOnly.e.buildIDs(EmbedItem{Audio: [][]float32{pcm}})
		assert.ErrorContains(t, err, "no audio tower")
	})
}

func TestGemma2Embedder_Embed(t *testing.T) {
	h := newFullEmbedder(t)
	img := synthImage(3, 8, 8)
	pcm := synthPCM(8000)

	norm := func(v []float32) float64 {
		var s float64
		for _, x := range v {
			s += float64(x) * float64(x)
		}
		return s
	}

	t.Run("text embedding is a finite unit vector of the embedding width", func(t *testing.T) {
		v, err := h.e.Embed(EmbedItem{Text: "hello world"})
		require.NoError(t, err)
		assert.Len(t, v, synthEmbDim)
		assert.True(t, allFinite(v))
		assert.InDelta(t, 1, norm(v), 1e-4)
	})

	t.Run("deterministic", func(t *testing.T) {
		a, err := h.e.Embed(EmbedItem{Text: "hello world"})
		require.NoError(t, err)
		b, err := h.e.Embed(EmbedItem{Text: "hello world"})
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("different texts give different embeddings", func(t *testing.T) {
		a, err := h.e.Embed(EmbedItem{Text: "hello world"})
		require.NoError(t, err)
		b, err := h.e.Embed(EmbedItem{Text: "a b c d e"})
		require.NoError(t, err)
		assert.NotEqual(t, a, b)
	})

	t.Run("empty item still embeds BOS and EOS", func(t *testing.T) {
		v, err := h.e.Embed(EmbedItem{})
		require.NoError(t, err)
		assert.Len(t, v, synthEmbDim)
		assert.True(t, allFinite(v))
	})

	t.Run("long text exercises the sliding-window mask", func(t *testing.T) {
		long := "hello world hello world hello world"
		v, err := h.e.Embed(EmbedItem{Text: long})
		require.NoError(t, err)
		assert.InDelta(t, 1, norm(v), 1e-4)
	})

	t.Run("an image changes the embedding and its pixels matter", func(t *testing.T) {
		textOnly, err := h.e.Embed(EmbedItem{Text: "a"})
		require.NoError(t, err)
		withImg, err := h.e.Embed(EmbedItem{Text: "a", Images: []*image.ImageTensor{img}})
		require.NoError(t, err)
		assert.NotEqual(t, textOnly, withImg)
		assert.InDelta(t, 1, norm(withImg), 1e-4)

		other := synthImage(3, 8, 8)
		for i := range other.Data {
			other.Data[i] = 1 - other.Data[i]
		}
		withOther, err := h.e.Embed(EmbedItem{Text: "a", Images: []*image.ImageTensor{other}})
		require.NoError(t, err)
		assert.NotEqual(t, withImg, withOther)
	})

	t.Run("audio changes the embedding", func(t *testing.T) {
		v, err := h.e.Embed(EmbedItem{Audio: [][]float32{pcm}})
		require.NoError(t, err)
		assert.True(t, allFinite(v))
		assert.InDelta(t, 1, norm(v), 1e-4)
		textOnly, err := h.e.Embed(EmbedItem{})
		require.NoError(t, err)
		assert.NotEqual(t, textOnly, v)
	})

	t.Run("mixed text, image and audio", func(t *testing.T) {
		v, err := h.e.Embed(EmbedItem{
			Text:   "a <|image|> b <|audio|>",
			Images: []*image.ImageTensor{img},
			Audio:  [][]float32{pcm},
		})
		require.NoError(t, err)
		assert.Len(t, v, synthEmbDim)
		assert.InDelta(t, 1, norm(v), 1e-4)
	})

	t.Run("a clip too short for the audio tower errors", func(t *testing.T) {
		_, err := h.e.Embed(EmbedItem{Audio: [][]float32{synthPCM(50)}})
		assert.Error(t, err)
	})

	t.Run("buildIDs errors propagate", func(t *testing.T) {
		_, err := h.e.Embed(EmbedItem{Text: "<|image|>"})
		assert.ErrorContains(t, err, "more <|image|> placeholders than images")
	})

	for _, pl := range []struct {
		name string
		p    gpuer.Platform
	}{{"cpu", gpuer.PLATFORM_CPU}, {"auto", gpuer.PLATFORM_AUTO}} {
		t.Run("matches the PyTorch reference on the real checkpoint/"+pl.name, func(t *testing.T) {
			requireRealGemma2(t)
			refs := loadGemma2E2ERefs(t)
			g, err := gpuer.New(pl.p)
			require.NoError(t, err)
			defer g.Close()
			if pl.name == "auto" && g.Driver.Name() == "cpu" {
				t.Skip("no GPU platform: the cpu case already ran")
			}
			e, err := newGemma2Embedder(g, gemma2CkptDir)
			require.NoError(t, err)
			defer e.Close()

			textCases := []struct{ name, text string }{
				{"text_query", "task: search result | query: What is the capital of France?"},
				{"text_document", "title: none | text: Paris is the capital and most populous city of France."},
				{"code_query", "task: code retrieval | query: reverse a singly linked list"},
				{"code_document", "title: list.go | text: func reverse(h *Node) *Node {\n\tvar prev *Node\n\tfor h != nil {\n\t\th.next, prev, h = prev, h, h.next\n\t}\n\treturn prev\n}"},
			}
			for _, tc := range textCases {
				t.Run(tc.name, func(t *testing.T) {
					ref := refs[tc.name]
					ids, _, err := e.buildIDs(EmbedItem{Text: tc.text})
					require.NoError(t, err)
					want := make([]int32, len(ref.InputIDs))
					for i, v := range ref.InputIDs {
						want[i] = int32(v)
					}
					require.Equal(t, want, ids, "token ids")
					vec, err := e.Embed(EmbedItem{Text: tc.text})
					require.NoError(t, err)
					gemma2Compare(t, tc.name, vec, ref.Embedding, 0.9999, 2e-3)
				})
			}

			pngImg, err := image.LoadImage(gemma2TestImagePNG)
			if err != nil {
				t.Skipf("no test image: %v", err)
			}
			t.Run("image", func(t *testing.T) {
				vec, err := e.Embed(EmbedItem{Images: []*image.ImageTensor{pngImg}})
				require.NoError(t, err)
				gemma2Compare(t, "image", vec, refs["image"].Embedding, 0.999, 2e-2)
			})
			t.Run("image_jpeg", func(t *testing.T) {
				jpg, err := image.LoadImage(gemma2TestImage)
				if err != nil {
					t.Skipf("no test jpeg: %v", err)
				}
				vec, err := e.Embed(EmbedItem{Images: []*image.ImageTensor{jpg}})
				require.NoError(t, err)
				gemma2Compare(t, "image_jpeg", vec, refs["image"].Embedding, 0.99999, 2e-3)
			})
			t.Run("mixed_text_image", func(t *testing.T) {
				item := EmbedItem{Text: "A photo of a mountain: <|image|>", Images: []*image.ImageTensor{pngImg}}
				ids, _, err := e.buildIDs(item)
				require.NoError(t, err)
				ref := refs["mixed_text_image"]
				require.Equal(t, len(ref.InputIDs), len(ids), "token count")
				for i := range ids {
					require.Equal(t, int32(ref.InputIDs[i]), ids[i], "id %d", i)
				}
				vec, err := e.Embed(item)
				require.NoError(t, err)
				gemma2Compare(t, "mixed", vec, ref.Embedding, 0.999, 2e-2)
			})
			t.Run("audio", func(t *testing.T) {
				wav, sr, err := audio.ReadWAVFile(gemma2AudioTestWav)
				if err != nil {
					t.Skipf("no speech.wav: %v", err)
				}
				require.Equal(t, 16000, sr)
				vec, err := e.Embed(EmbedItem{Audio: [][]float32{wav[:16000*5]}})
				require.NoError(t, err)
				gemma2Compare(t, "audio", vec, refs["audio"].Embedding, 0.9999, 5e-3)
			})
		})
	}
}
