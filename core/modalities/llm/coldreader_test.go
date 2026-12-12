package llm

import (
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// TestColdReader: the reader delivers the layers in order with the right bytes, never runs more than len(scratch) jobs ahead of the consumer, reuses a buffer only after
// waitFree for it returned, passes a read error to the job that hit it, and stops when closed early.
func TestColdReader(t *testing.T) {
	layers := []int{5, 6, 7, 8, 9, 10, 11}
	newScratch := func(k int) [][]byte {
		s := make([][]byte, k)
		for i := range s {
			s[i] = make([]byte, 8)
		}
		return s
	}
	read := func(layer int, dst []byte) (int, error) {
		copy(dst, fmt.Sprintf("L%02d", layer))
		return 3, nil
	}

	t.Run("in order and bounded read-ahead", func(t *testing.T) {
		var mu sync.Mutex
		reads, maxAhead, consumed := 0, 0, 0
		counting := func(layer int, dst []byte) (int, error) {
			mu.Lock()
			reads++
			if a := reads - consumed; a > maxAhead {
				maxAhead = a
			}
			mu.Unlock()
			return read(layer, dst)
		}
		r := startColdReader(layers, newScratch(3), counting, func(int) error { return nil })
		defer r.close()
		time.Sleep(20 * time.Millisecond) // let it run ahead as far as it may
		for j, l := range layers {
			b, err := r.take(j)
			require.NoError(t, err)
			require.Equal(t, fmt.Sprintf("L%02d", l), string(b))
			mu.Lock()
			consumed++
			mu.Unlock()
			r.release(j)
		}
		mu.Lock()
		defer mu.Unlock()
		require.Equal(t, len(layers), reads)
		require.LessOrEqual(t, maxAhead, 3+1, "the reader holds at most len(scratch) layers beyond the consumer")
	})

	t.Run("a buffer is reused only after waitFree", func(t *testing.T) {
		var mu sync.Mutex
		freed := map[int]int{}
		r := startColdReader(layers, newScratch(2), read, func(k int) error {
			mu.Lock()
			freed[k]++
			mu.Unlock()
			return nil
		})
		defer r.close()
		for j := range layers {
			_, err := r.take(j)
			require.NoError(t, err)
			r.release(j)
		}
		mu.Lock()
		defer mu.Unlock()
		require.Equal(t, len(layers), freed[0]+freed[1])
	})

	t.Run("read error reaches its job", func(t *testing.T) {
		boom := errors.New("boom")
		r := startColdReader(layers, newScratch(2), func(layer int, dst []byte) (int, error) {
			if layer == 7 {
				return 0, boom
			}
			return read(layer, dst)
		}, func(int) error { return nil })
		defer r.close()
		for j := 0; j < 2; j++ {
			_, err := r.take(j)
			require.NoError(t, err)
			r.release(j)
		}
		_, err := r.take(2)
		require.ErrorIs(t, err, boom)
	})

	t.Run("close stops a reader that waits for the consumer", func(t *testing.T) {
		r := startColdReader(layers, newScratch(2), read, func(int) error { return nil })
		done := make(chan struct{})
		go func() { r.close(); r.close(); close(done) }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("close did not return")
		}
	})
}
