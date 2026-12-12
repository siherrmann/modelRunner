package embedding

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// withModel is a mock API on which the embedding model at path loads as "e".
func withModel(t *testing.T, path string) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_EMBEDDING, Path: path}).Return(&model.Model{ID: "e"}, nil)
	return api
}

// embedded returns the set with a vector of n components per item.
func embedded(n int) func(context.Context, *model.EmbeddingSet) (*model.EmbeddingSet, error) {
	return func(_ context.Context, e *model.EmbeddingSet) (*model.EmbeddingSet, error) {
		out := *e
		out.Items = append([]model.Embedding(nil), e.Items...)
		for i := range out.Items {
			out.Items[i].Vector = make([]float32, n)
			out.Items[i].Vector[0] = 1
		}
		out.Dim = n
		return &out, nil
	}
}

func TestSet_Columns(t *testing.T) {
	t.Run("item, input, dim and vector", func(t *testing.T) {
		assert.Equal(t, []string{"item", "input", "dim", "vector"}, (&Set{}).Columns())
	})
}

func TestSet_Rows(t *testing.T) {
	t.Run("a row per item with the head of its vector", func(t *testing.T) {
		s := &Set{Items: []model.Embedding{{Text: "a", Vector: []float32{0.5, -0.25}}, {Image: "x.png", Vector: []float32{1, 0, 0, 0, 0}}}}
		assert.Equal(t, [][]string{
			{"0", "a", "2", "0.5000 -0.2500"},
			{"1", "image:x.png", "5", "1.0000 0.0000 0.0000 0.0000 ..."},
		}, s.Rows())
	})
}

func Test_input(t *testing.T) {
	t.Run("names the text and the files of an item", func(t *testing.T) {
		assert.Equal(t, "a image:x.png audio:y.wav", input(model.Embedding{Text: "a", Image: "x.png", Audio: "y.wav"}))
		assert.Equal(t, "audio:y.wav", input(model.Embedding{Audio: "y.wav"}))
	})
}

func Test_head(t *testing.T) {
	t.Run("a short vector is shown whole", func(t *testing.T) {
		assert.Equal(t, "1.0000", head([]float32{1}))
	})
	t.Run("a long vector is cut with an ellipsis", func(t *testing.T) {
		assert.Equal(t, "0.0000 0.0000 0.0000 0.0000 ...", head(make([]float32, 9)))
	})
	t.Run("an empty vector is empty", func(t *testing.T) {
		assert.Empty(t, head(nil))
	})
}

func TestResource(t *testing.T) {
	t.Run("create embedding prints a row per item", func(t *testing.T) {
		api := withModel(t, "./mini")
		api.EXPECT().CreateEmbedding(mock.Anything, &model.EmbeddingSet{Model: "e", Items: []model.Embedding{{Text: "a cat"}, {Text: "a, dog"}}}).
			RunAndReturn(embedded(2))

		out, _, err := clitest.Run(t, api, Resource, "", "create", "embedding", "--model", "./mini", "--text", "a cat", "--text", "a, dog")
		require.NoError(t, err)
		assert.Equal(t, "ITEM  INPUT   DIM  VECTOR\n0     a cat   2    1.0000 0.0000\n1     a, dog  2    1.0000 0.0000\n", out)
	})

	t.Run("stdin, images, audio and the dimension go into the set in that order", func(t *testing.T) {
		api := withModel(t, "./eg2")
		want := &model.EmbeddingSet{Model: "e", Dim: 3, Items: []model.Embedding{{Text: "t"}, {Text: "from stdin"}, {Image: "x.png"}, {Audio: "y.wav"}}}
		api.EXPECT().CreateEmbedding(mock.Anything, want).RunAndReturn(embedded(3))

		out, _, err := clitest.Run(t, api, Resource, "from stdin", "create", "embedding", "-m", "./eg2", "-t", "t", "--stdin", "--image", "x.png", "--audio", "y.wav", "--dim", "3", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"dim": 3`)
		assert.Contains(t, out, `"text": "from stdin"`)
	})

	t.Run("-o id is refused: an embedding has no keys", func(t *testing.T) {
		api := withModel(t, "./mini")
		api.EXPECT().CreateEmbedding(mock.Anything, mock.Anything).RunAndReturn(embedded(1))
		_, _, err := clitest.Run(t, api, Resource, "", "create", "embedding", "--model", "./mini", "--text", "a", "-o", "id")
		assert.ErrorIs(t, err, cli.ErrOutput)
	})

	t.Run("nothing to embed is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "embedding", "--model", "./mini")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("without --model the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "embedding", "--text", "a")
		assert.ErrorContains(t, err, "model")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := withModel(t, "./mini")
		boom := errors.New("boom")
		api.EXPECT().CreateEmbedding(mock.Anything, mock.Anything).Return(nil, boom)
		_, errOut, err := clitest.Run(t, api, Resource, "", "create", "embedding", "--model", "./mini", "--text", "a")
		assert.ErrorIs(t, err, boom)
		assert.Contains(t, errOut, "boom")
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "embedding", "--model", "./nope", "--text", "a")
		assert.ErrorIs(t, err, boom)
	})
}
