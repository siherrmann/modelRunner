package filler

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
)

func TestFiller_Stats(t *testing.T) {
	t.Run("a new filler has zero counters", func(t *testing.T) {
		f := &Filler{}
		assert.Equal(t, Stats{}, f.Stats())
	})
	t.Run("returns a copy of the counters", func(t *testing.T) {
		f := &Filler{}
		f.addAppended(time.Millisecond)
		st := f.Stats()
		st.BlocksAppended = 99
		assert.Equal(t, 1, f.Stats().BlocksAppended)
	})
}

func TestFiller_text(t *testing.T) {
	t.Run("decodes the tokens", func(t *testing.T) {
		f := &Filler{Dec: byteTok{}}
		assert.Equal(t, "hello", f.text(tokens("hello")))
	})
	t.Run("a decode error gives the empty text", func(t *testing.T) {
		f := &Filler{Dec: failTok{}}
		assert.Equal(t, "", f.text(tokens("hello")))
	})
}

func TestFiller_addAppended(t *testing.T) {
	t.Run("counts blocks and nanoseconds", func(t *testing.T) {
		f := &Filler{}
		f.addAppended(3 * time.Nanosecond)
		f.addAppended(4 * time.Nanosecond)
		assert.Equal(t, Stats{BlocksAppended: 2, AppendNanos: 7}, f.Stats())
	})
}
