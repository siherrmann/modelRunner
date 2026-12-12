package modelrunner

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/model"
)

func TestModelRunner_ListVoice(t *testing.T) {
	ctx := context.Background()

	t.Run("lists the voices of the model", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "tts", model.KIND_SPEECH, &fakeSpeaker{voices: []string{"alba", "peter_yearsley"}})
		got, err := mr.ListVoice(ctx, model.VoiceFilter{Model: "tts"})
		require.NoError(t, err)
		assert.Equal(t, []model.Voice{{Name: "alba"}, {Name: "peter_yearsley"}}, got)
	})

	t.Run("a model without voices lists none", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "tts", model.KIND_SPEECH, &fakeSpeaker{})
		got, err := mr.ListVoice(ctx, model.VoiceFilter{Model: "tts"})
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("a filter without a model is invalid", func(t *testing.T) {
		_, err := testRunner(t).ListVoice(ctx, model.VoiceFilter{})
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("a model of another kind is refused", func(t *testing.T) {
		mr := testRunner(t)
		addFake(mr, "e", model.KIND_EMBEDDING, &plainEngine{})
		_, err := mr.ListVoice(ctx, model.VoiceFilter{Model: "e"})
		assert.ErrorIs(t, err, model.ErrKind)
	})

	t.Run("an engine error names the model", func(t *testing.T) {
		mr := testRunner(t)
		boom := errors.New("boom")
		addFake(mr, "tts", model.KIND_SPEECH, &fakeSpeaker{err: boom})
		_, err := mr.ListVoice(ctx, model.VoiceFilter{Model: "tts"})
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, `model "tts"`)
	})
}
