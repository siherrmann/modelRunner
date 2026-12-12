package audio

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"

	"github.com/siherrmann/modelrunner/core/pipeline"
)

func newTestSTTSession(t *testing.T, ctx context.Context) (*AudioPipeline, pipeline.Session[pipeline.AudioChunk]) {
	t.Helper()
	pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, "mock_model.gguf")
	t.Cleanup(func() { _ = pipe.Close() })
	sess, err := pipe.NewSession(ctx)
	require.NoError(t, err)
	t.Cleanup(func() { _ = sess.Close() })
	return pipe, sess
}

func drainSession(sess pipeline.Session[pipeline.AudioChunk]) []pipeline.AudioChunk {
	var chunks []pipeline.AudioChunk
	for c := range sess.Run() {
		chunks = append(chunks, c)
	}
	return chunks
}

func TestAudioPipeline_NewSession(t *testing.T) {
	t.Run("requires a runner", func(t *testing.T) {
		pipe := &AudioPipeline{}
		sess, err := pipe.NewSession(context.Background())
		assert.Nil(t, sess)
		assert.ErrorContains(t, err, "runner is nil")
	})

	t.Run("returns a usable session when a runner exists", func(t *testing.T) {
		_, sess := newTestSTTSession(t, context.Background())
		require.NotNil(t, sess)
	})

	t.Run("accepts options", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, "mock_model.gguf")
		defer pipe.Close()
		sess, err := pipe.NewSession(context.Background(), func(o *pipeline.Options) {})
		require.NoError(t, err)
		defer sess.Close()
		assert.NotNil(t, sess)
	})

	t.Run("conformance", func(t *testing.T) {
		var _ pipeline.Pipeline[pipeline.AudioChunk] = (*AudioPipeline)(nil)
	})
}

func Test_audioSTTSession_Prefill(t *testing.T) {
	t.Run("accepts pcm input", func(t *testing.T) {
		_, sess := newTestSTTSession(t, context.Background())
		assert.NoError(t, sess.Prefill(make([]float32, 160)))
	})

	t.Run("accepts a wav path", func(t *testing.T) {
		_, sess := newTestSTTSession(t, context.Background())
		assert.NoError(t, sess.Prefill("clip.wav"))
	})

	t.Run("rejects a task other than speech to text instead of silently accepting it", func(t *testing.T) {
		_, sess := newTestSTTSession(t, context.Background())
		err := sess.Prefill(AudioInput{Task: "tts", PCM: make([]float32, 10)})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unknown task")
	})

	t.Run("propagates a malformed input error", func(t *testing.T) {
		_, sess := newTestSTTSession(t, context.Background())
		assert.ErrorContains(t, sess.Prefill(12345), "invalid input type")
	})

	t.Run("an explicit transcribe task is accepted", func(t *testing.T) {
		_, sess := newTestSTTSession(t, context.Background())
		assert.NoError(t, sess.Prefill(AudioInput{Task: "transcribe", PCM: make([]float32, 10)}))
	})

	t.Run("a tts pipeline rejects an input without its own task", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("tts", gpuer.PLATFORM_CPU, "mock_model.gguf")
		defer pipe.Close()
		sess, err := pipe.NewSession(context.Background())
		require.NoError(t, err)
		defer sess.Close()
		assert.Error(t, sess.Prefill(AudioInput{PCM: make([]float32, 10)}))
	})
}

func Test_audioSTTSession_Run(t *testing.T) {
	t.Run("round-trips through the same transcribe path as Run", func(t *testing.T) {
		pipe, sess := newTestSTTSession(t, context.Background())
		require.NoError(t, sess.Prefill(make([]float32, 16000)))

		chunks := drainSession(sess)
		require.Len(t, chunks, 1)
		got := chunks[0]
		require.Error(t, got.Err)
		assert.True(t, got.Done)

		_, errRun := pipe.Run(context.Background(), make([]float32, 16000))
		require.Error(t, errRun)
		assert.Equal(t, errRun.Error(), got.Err.Error())
	})

	t.Run("before Prefill it errors instead of transcribing garbage", func(t *testing.T) {
		_, sess := newTestSTTSession(t, context.Background())
		chunks := drainSession(sess)
		require.Len(t, chunks, 1)
		assert.ErrorContains(t, chunks[0].Err, "Prefill")
		assert.True(t, chunks[0].Done)
	})

	t.Run("a cancelled context does not block the producer", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		_, sess := newTestSTTSession(t, ctx)
		require.NoError(t, sess.Prefill(make([]float32, 16000)))
		cancel()
		ch := sess.Run()
		done := make(chan struct{})
		go func() {
			for range ch {
			}
			close(done)
		}()
		select {
		case <-done:
		case <-time.After(30 * time.Second):
			require.FailNow(t, "session channel was never closed after cancellation")
		}
	})
}

func Test_audioSTTSession_Close(t *testing.T) {
	t.Run("cancels the session context", func(t *testing.T) {
		pipe := NewAudioPipelineWithRunner("stt", gpuer.PLATFORM_CPU, "mock_model.gguf")
		defer pipe.Close()
		s, err := pipe.NewSession(context.Background())
		require.NoError(t, err)
		sess := s.(*audioSTTSession)
		require.NoError(t, sess.Close())
		assert.Error(t, sess.ctx.Err())
	})

	t.Run("is idempotent", func(t *testing.T) {
		_, sess := newTestSTTSession(t, context.Background())
		assert.NoError(t, sess.Close())
		assert.NoError(t, sess.Close())
	})

	t.Run("a zero session closes without a cancel func", func(t *testing.T) {
		assert.NoError(t, (&audioSTTSession{}).Close())
	})
}
