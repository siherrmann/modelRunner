package modelrunner

import (
	"context"
	"fmt"
	"slices"

	"github.com/siherrmann/modelrunner/core/media/audio"
	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/embed"
	"github.com/siherrmann/modelrunner/model"
)

// embedder is a loaded embedding model: it embeds texts and, an
// EmbeddingGemma 2 checkpoint, images and audio.
type embedder interface {
	CreateEmbedding(ctx context.Context, in embed.EmbedInput) (embed.EmbedResult, error)
}

// loadEmbedding loads the embedding checkpoint at m.Path (BERT family or
// EmbeddingGemma 2).
func (mr *ModelRunner) loadEmbedding(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p := embed.NewEmbedPipeline(mr.o.Platform, m.Path)
	if err := p.Load(nil); err != nil {
		return nil, fmt.Errorf("load embedding %s: %w", m.Path, err)
	}
	return p, nil
}

// CreateEmbedding embeds the items of e on the model e.Model, one
// L2-normalised vector per item in their order; e.Dim > 0 truncates every
// vector to its first e.Dim components (Matryoshka) and normalises it again.
// An item is a text, an image or audio file, or a text with them.
func (mr *ModelRunner) CreateEmbedding(ctx context.Context, e *model.EmbeddingSet) (*model.EmbeddingSet, error) {
	if err := model.Validate(e, model.TAG_CREATE); err != nil {
		return nil, err
	}
	in, err := embedInput(e)
	if err != nil {
		return nil, err
	}
	em, done, err := engineOf[embedder](mr, e.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	res, err := em.CreateEmbedding(ctx, in)
	if err != nil {
		return nil, fmt.Errorf("create embedding on model %q: %w", e.Model, err)
	}
	if len(res.Embeddings) != len(e.Items) {
		return nil, fmt.Errorf("create embedding on model %q: %d vectors for %d items", e.Model, len(res.Embeddings), len(e.Items))
	}
	out := *e
	out.Items = slices.Clone(e.Items)
	for i, v := range res.Embeddings {
		out.Items[i].Vector = v
	}
	out.Dim = res.Dim
	return &out, nil
}

// embedInput is the input of the embed engine for e: the texts alone when no
// item carries media, so a text-only checkpoint takes them, else one item
// each with its image and audio read from their files.
func embedInput(e *model.EmbeddingSet) (embed.EmbedInput, error) {
	in := embed.EmbedInput{Dim: e.Dim}
	media := false
	for i, it := range e.Items {
		if it.Text == "" && it.Image == "" && it.Audio == "" {
			return embed.EmbedInput{}, fmt.Errorf("%w: item %d has no text, image or audio", model.ErrInvalid, i)
		}
		media = media || it.Image != "" || it.Audio != ""
	}
	if !media {
		for _, it := range e.Items {
			in.Texts = append(in.Texts, it.Text)
		}
		return in, nil
	}
	for i, it := range e.Items {
		item := embed.EmbedItem{Text: it.Text}
		if it.Image != "" {
			img, err := image.LoadImage(it.Image)
			if err != nil {
				return embed.EmbedInput{}, fmt.Errorf("item %d: %w", i, err)
			}
			item.Images = []*image.ImageTensor{img}
		}
		if it.Audio != "" {
			pcm, rate, err := audio.ReadAudioFile(it.Audio)
			if err != nil {
				return embed.EmbedInput{}, fmt.Errorf("item %d: %w", i, err)
			}
			item.Audio, item.AudioSampleRate = [][]float32{pcm}, rate
		}
		in.Items = append(in.Items, item)
	}
	return in, nil
}
