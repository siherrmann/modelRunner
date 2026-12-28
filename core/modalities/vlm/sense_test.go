package vlm

import (
	"errors"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// countingSense takes numbers and gives each a row of width 2; 1 is not taken. loads and closes count what the tower did.
func countingSense(t *testing.T) (s *sense[int], loads, closes *int) {
	t.Helper()
	env := newCPUEnv(t)
	loads, closes = new(int), new(int)
	return &sense[int]{
		g: env.G, width: 2,
		hash: func(m int) [32]byte { return [32]byte{byte(m)} },
		rows: func(m int) (int, error) {
			if m == 1 {
				return 0, errors.New("too small")
			}
			return 1, nil
		},
		load: func(g *gpuer.Gpuer) (*tower[int], error) {
			*loads++
			return &tower[int]{
				encode: func(m int) (backend.DevicePtr, error) {
					return backend.AllocSlice(g.Driver, []float32{float32(m), 0})
				},
				close: func() { *closes++ },
			}, nil
		},
	}, loads, closes
}

func TestSense_Encode(t *testing.T) {
	t.Run("the tower is there only for media it has not seen", func(t *testing.T) {
		s, loads, closes := countingSense(t)
		first, err := s.Encode([]int{4, 6})
		require.NoError(t, err)
		again, err := s.Encode([]int{6, 4})
		require.NoError(t, err)
		assert.Equal(t, [][]byte{first[1], first[0]}, again)
		assert.NotEqual(t, first[0], first[1])
		assert.Equal(t, []int{1, 1}, []int{*loads, *closes})
	})
	t.Run("nothing to encode loads nothing", func(t *testing.T) {
		s, loads, _ := countingSense(t)
		out, err := s.Encode(nil)
		assert.NoError(t, err)
		assert.Empty(t, out)
		assert.Zero(t, *loads)
	})
	t.Run("an error releases the tower", func(t *testing.T) {
		s, _, closes := countingSense(t)
		_, err := s.Encode([]int{4, 1})
		assert.ErrorContains(t, err, "number 2: too small")
		assert.Equal(t, 1, *closes)
	})
	t.Run("a tower that does not load", func(t *testing.T) {
		s, _, _ := countingSense(t)
		s.load = func(*gpuer.Gpuer) (*tower[int], error) { return nil, errors.New("gone") }
		_, err := s.Encode([]int{4})
		assert.ErrorContains(t, err, "loading the tower: gone")
	})
}

func TestSense_encodeOne(t *testing.T) {
	s, _, _ := countingSense(t)
	tw, err := s.load(s.g)
	require.NoError(t, err)
	t.Run("reads the rows back", func(t *testing.T) {
		data, err := s.encodeOne(tw, 4)
		require.NoError(t, err)
		assert.Len(t, data, 8)
	})
	t.Run("a medium without a place", func(t *testing.T) {
		_, err := s.encodeOne(tw, 1)
		assert.ErrorContains(t, err, "too small")
	})
	t.Run("a tower that fails", func(t *testing.T) {
		_, err := s.encodeOne(&tower[int]{encode: func(int) (backend.DevicePtr, error) { return nil, errors.New("no memory") }}, 4)
		assert.ErrorContains(t, err, "no memory")
	})
}

func TestSense_recall(t *testing.T) {
	t.Run("what is used stays longest", func(t *testing.T) {
		s := &sense[int]{}
		a, b := [32]byte{1}, [32]byte{2}
		assert.Nil(t, s.recall(a))
		s.keep(a, []byte{1})
		s.keep(b, []byte{2})
		assert.Equal(t, []byte{1}, s.recall(a))
		assert.Equal(t, [][32]byte{b, a}, s.order)
	})
}

func TestSense_keep(t *testing.T) {
	t.Run("makes room by dropping the longest unused", func(t *testing.T) {
		s := &sense[int]{}
		half := make([]byte, SENSE_CACHE_BYTES/2)
		for i := range 3 {
			s.keep([32]byte{byte(i)}, half)
		}
		assert.Equal(t, [][32]byte{{1}, {2}}, s.order)
		assert.Equal(t, SENSE_CACHE_BYTES, s.bytes)
	})
}

func TestSense_forget(t *testing.T) {
	t.Run("one, and one that is not there", func(t *testing.T) {
		s := &sense[int]{}
		s.keep([32]byte{1}, []byte{1, 2})
		s.forget([32]byte{9})
		assert.Equal(t, 2, s.bytes)
		s.forget([32]byte{1})
		assert.Zero(t, s.bytes)
		assert.Empty(t, s.order)
		assert.Empty(t, s.kept)
	})
}

func TestSense_Close(t *testing.T) {
	t.Run("forgets everything, also twice", func(t *testing.T) {
		s := &sense[int]{}
		s.keep([32]byte{1}, []byte{1})
		assert.NoError(t, s.Close())
		assert.NoError(t, s.Close())
		assert.Zero(t, s.bytes)
		assert.Nil(t, s.recall([32]byte{1}))
	})
}
