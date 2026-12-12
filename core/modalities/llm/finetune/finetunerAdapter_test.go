package finetune

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/training/weights/weightstest"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_FineTuner_restore(t *testing.T) {
	open := func(t *testing.T) (*FineTuner, string) {
		dir := t.TempDir()
		_, _, image := weightstest.Fixture(t, weightstest.Quants[0], 9)
		path := filepath.Join(dir, "m.gguf")
		require.NoError(t, os.WriteFile(path, image, 0o600))
		f, err := New(path, Options{Platform: gpuer.PLATFORM_CPU})
		require.NoError(t, err)
		t.Cleanup(func() { _ = f.Close() })
		return f, dir
	}
	examples := []model.TrainExample{{Tokens: []int32{1, 2, 3, 4, 5}}}
	train := func(t *testing.T, f *FineTuner, out string) {
		o := model.DefaultTrainOptions()
		o.Out, o.Epochs, o.LoRA.Targets = out, 1, []string{"all"}
		_, err := f.CreateAdapter(context.Background(), examples, nil, o)
		require.NoError(t, err)
	}

	t.Run("without a chosen adapter the base model is attached", func(t *testing.T) {
		f, dir := open(t)
		train(t, f, filepath.Join(dir, "a.safetensors"))
		assert.Nil(t, f.ad, "CreateAdapter detached what it trained")
		_, err := f.newAdapter(model.DefaultLoRAOptions())
		require.NoError(t, err)
		require.NoError(t, f.restore())
		assert.Nil(t, f.ad)
	})

	t.Run("the adapter SetAdapter chose is attached again", func(t *testing.T) {
		f, dir := open(t)
		path := filepath.Join(dir, "a.safetensors")
		train(t, f, path)
		require.NoError(t, f.SetAdapter(path, 1))
		chosen := f.ad
		train(t, f, filepath.Join(dir, "b.safetensors"))
		require.NotNil(t, f.ad)
		assert.NotSame(t, chosen, f.ad, "loaded again from its file")
		assert.Equal(t, path, f.path)

		f.clearAdapter()
		require.NoError(t, f.restore())
		assert.NotNil(t, f.ad)
	})

	t.Run("a chosen file that is gone is an error", func(t *testing.T) {
		f, dir := open(t)
		path := filepath.Join(dir, "a.safetensors")
		train(t, f, path)
		require.NoError(t, f.SetAdapter(path, 1))
		require.NoError(t, os.Remove(path))
		assert.Error(t, f.restore())
	})
}
