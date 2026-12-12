package modelcmd

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// loading is a mock API on which load loads as "gemma" and shows as got.
func loading(t *testing.T, load *model.Model, got *model.Model) *mocks.MockAPI {
	t.Helper()
	api := clitest.NewAPI(t)
	api.EXPECT().CreateModel(mock.Anything, load).Return(&model.Model{ID: "gemma"}, nil)
	api.EXPECT().GetModel(mock.Anything, "gemma").Return(got, nil)
	return api
}

// gemma is the model the tests load.
var gemma = &model.Model{ID: "gemma", Kind: model.KIND_COMPLETION, Path: "./gemma.gguf", Architecture: "gemma4"}

func TestModel_Columns(t *testing.T) {
	t.Run("the identity and the status", func(t *testing.T) {
		assert.Equal(t, []string{"id", "kind", "path", "architecture", "status"}, (&Model{}).Columns())
	})
}

func TestModel_Rows(t *testing.T) {
	t.Run("one row", func(t *testing.T) {
		assert.Equal(t, [][]string{{"gemma", "completion", "./gemma.gguf", "gemma4", "loaded"}}, (&Model{Model: *gemma}).Rows())
	})
}

func TestModel_Keys(t *testing.T) {
	t.Run("the id", func(t *testing.T) {
		assert.Equal(t, []string{"gemma"}, (&Model{Model: *gemma}).Keys())
	})
}

func Test_status(t *testing.T) {
	for _, tc := range []struct {
		name string
		m    model.Model
		want string
	}{
		{"a loaded model", model.Model{}, "loaded"},
		{"the active model", model.Model{Active: true}, "active"},
		{"a model still loading", model.Model{Loading: true, Active: true}, "loading"},
		{"an error wins", model.Model{Err: "out of memory", Loading: true}, "error: out of memory"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, status(tc.m))
		})
	}
}

func TestResource(t *testing.T) {
	load := &model.Model{Kind: model.KIND_COMPLETION, Path: "./gemma.gguf"}

	t.Run("get model loads the checkpoint and shows it", func(t *testing.T) {
		out, _, err := clitest.Run(t, loading(t, load, gemma), Resource, "", "get", "model", "./gemma.gguf")
		require.NoError(t, err)
		assert.Contains(t, out, "ARCHITECTURE")
		assert.Contains(t, out, "gemma4")
		assert.Contains(t, out, "loaded")
	})

	t.Run("--kind and the load flags reach the load, -o json prints the model", func(t *testing.T) {
		emb := &model.Model{Kind: model.KIND_EMBEDDING, Path: "./minilm", Adapter: "a.safetensors", AdapterScale: 0.5}
		out, _, err := clitest.Run(t, loading(t, emb, &model.Model{ID: "gemma", Kind: model.KIND_EMBEDDING, Path: "./minilm"}), Resource, "",
			"get", "model", "./minilm", "--kind", "embedding", "--adapter", "a.safetensors", "--adapter-scale", "0.5", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"kind": "embedding"`)
	})

	t.Run("-o id prints the id", func(t *testing.T) {
		out, _, err := clitest.Run(t, loading(t, load, gemma), Resource, "", "get", "model", "./gemma.gguf", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "gemma\n", out)
	})

	t.Run("the path is required", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "get", "model")
		assert.Error(t, err)
	})

	t.Run("a model that does not load is an error", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("no checkpoint")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "model", "./gemma.gguf")
		assert.ErrorIs(t, err, boom)
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreateModel(mock.Anything, mock.Anything).Return(&model.Model{ID: "gemma"}, nil)
		api.EXPECT().GetModel(mock.Anything, "gemma").Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "model", "./gemma.gguf")
		assert.ErrorIs(t, err, boom)
	})
}
