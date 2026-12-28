package llm

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// blockFile is a file of two and a half sectors.
func blockFile(t *testing.T) (string, []byte) {
	t.Helper()
	data := make([]byte, 5*ioAlign/2)
	for i := range data {
		data[i] = byte(i * 7 >> 3)
	}
	path := filepath.Join(t.TempDir(), "blocks.bin")
	require.NoError(t, os.WriteFile(path, data, 0o600))
	return path, data
}

// directReader reads the file at path.
func directReader(t *testing.T, path string) *directFile {
	t.Helper()
	d, err := openDirectReader(path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Close() })
	return d
}

// smallCache describes a cache of two layers with 5 experts of a sector each, at a new path. The first expert of a layer is for VRAM.
func smallCache(t *testing.T) (*expertCacheFile, []expertSlab) {
	t.Helper()
	c := &expertCacheFile{path: filepath.Join(t.TempDir(), "c.bin"), layers: []int{1, 4},
		offsets: []int64{expertCacheHd, expertCacheHd + 5*ioAlign, expertCacheHd + 10*ioAlign}, slotSize: 5 * ioAlign, unit: ioAlign, experts: 5}
	var slabs []expertSlab
	for i := range 2 {
		b := alignedBytes(5 * ioAlign)
		for j := range b {
			b[j] = byte(10*i + 1 + j/ioAlign)
		}
		slabs = append(slabs, expertSlab{unit: ioAlign, hot: b[:ioAlign], host: b[ioAlign:]})
	}
	return c, slabs
}

// writeSmallCache writes the complete file of smallCache.
func writeSmallCache(t *testing.T) (*expertCacheFile, []expertSlab) {
	t.Helper()
	c, slabs := smallCache(t)
	w := c.createWriter(false)
	require.NotNil(t, w)
	w.writeLayer(4, slabs[1])
	w.writeLayer(1, slabs[0])
	w.finish(false)
	require.True(t, c.valid())
	return c, slabs
}

func TestAlignedBytes(t *testing.T) {
	t.Run("begins on a sector", func(t *testing.T) {
		for _, n := range []int{ioAlign, 3 * ioAlign} {
			b := alignedBytes(n)
			assert.Len(t, b, n)
			assert.True(t, isAligned(b, 0))
		}
	})
}

func TestGrow(t *testing.T) {
	t.Run("only when it is too small", func(t *testing.T) {
		var buf []byte
		a := grow(&buf, 10)
		assert.Len(t, a, 10)
		assert.Len(t, buf, ioAlign, "whole sectors")
		assert.Same(t, &a[0], &grow(&buf, ioAlign)[0])
		assert.Len(t, grow(&buf, ioAlign+1), ioAlign+1)
		assert.True(t, isAligned(buf, 0))
	})
}

func TestIsAligned(t *testing.T) {
	b := alignedBytes(2 * ioAlign)
	for name, c := range map[string]struct {
		p    []byte
		off  int64
		want bool
	}{"all": {b, ioAlign, true}, "offset": {b, 1, false}, "address": {b[1 : ioAlign+1], 0, false}, "length": {b[:100], 0, false}, "nothing": {nil, 0, false}} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, c.want, isAligned(c.p, c.off)) })
	}
}

func TestOpenDirectReader(t *testing.T) {
	t.Run("a missing file", func(t *testing.T) {
		_, err := openDirectReader(filepath.Join(t.TempDir(), "absent"))
		assert.Error(t, err)
	})
}

func TestDirectFile_Close(t *testing.T) {
	t.Run("no reads afterwards", func(t *testing.T) {
		path, _ := blockFile(t)
		d, err := openDirectReader(path)
		require.NoError(t, err)
		require.NoError(t, d.Close())
		assert.Error(t, d.readAt(make([]byte, 4), 0, new([]byte)))
	})
}

func TestDirectFile_readView(t *testing.T) {
	path, data := blockFile(t)
	d := directReader(t, path)
	var bounce []byte
	t.Run("across sectors, up to the end", func(t *testing.T) {
		for _, c := range [][2]int64{{0, 10}, {ioAlign - 5, 11}, {int64(len(data)) - 3, 3}} {
			got, err := d.readView(c[0], c[1], &bounce)
			require.NoError(t, err)
			assert.Equal(t, data[c[0]:][:c[1]], got)
		}
	})
	t.Run("past the end", func(t *testing.T) {
		_, err := d.readView(int64(len(data))-3, 4, &bounce)
		assert.Error(t, err)
	})
}

func TestDirectFile_readAt(t *testing.T) {
	path, data := blockFile(t)
	d := directReader(t, path)
	var bounce []byte
	for name, c := range map[string]struct {
		off int64
		dst []byte
	}{"aligned": {ioAlign, alignedBytes(ioAlign)}, "unaligned": {ioAlign - 5, make([]byte, 11)}, "empty": {1, []byte{}}} {
		t.Run(name, func(t *testing.T) {
			require.NoError(t, d.readAt(c.dst, c.off, &bounce))
			assert.Equal(t, data[c.off:][:len(c.dst)], c.dst)
		})
	}
	t.Run("past the end", func(t *testing.T) {
		assert.Error(t, d.readAt(make([]byte, 8), int64(len(data))-4, &bounce))
		assert.Error(t, d.readAt(alignedBytes(2*ioAlign), 2*ioAlign, &bounce))
	})
}

func TestCheckpointKey(t *testing.T) {
	key := func(t *testing.T, path string) string {
		k, ok := checkpointKey(path)
		require.True(t, ok)
		return k
	}
	t.Run("a file, until it changes", func(t *testing.T) {
		path, data := blockFile(t)
		first := key(t, path)
		assert.Equal(t, first, key(t, path))
		require.NoError(t, os.WriteFile(path, data[1:], 0o600))
		assert.NotEqual(t, first, key(t, path))
	})
	t.Run("a directory, until one of its weight files changes", func(t *testing.T) {
		dir := t.TempDir()
		write := func(name, text string) {
			require.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte(text), 0o600))
		}
		write("a.safetensors", "a")
		first := key(t, dir)
		write("notes.txt", "n")
		assert.Equal(t, first, key(t, dir))
		write("a.safetensors", "ab")
		assert.NotEqual(t, first, key(t, dir))
	})
	t.Run("nothing there", func(t *testing.T) {
		_, ok := checkpointKey(filepath.Join(t.TempDir(), "absent"))
		assert.False(t, ok)
	})
}

func TestExpertCacheName(t *testing.T) {
	store := func(kept uint32) *expertStore {
		g := testGeometry(t, kept, kept, 512, 256)
		return &expertStore{experts: 4, layers: 1, unitBytes: g.unitBytes(), geometry: []expertGeometry{g}, stored: []expertLayout{{parts: []expertPart{{0, 3, 8, 1}}}}}
	}
	t.Run("formats of the checkpoint", func(t *testing.T) {
		name, replaces := expertCacheName("a", store(8), []int{0})
		assert.Regexp(t, `^experts-[0-9a-f]{20}\.bin$`, name)
		assert.Empty(t, replaces)
		other, _ := expertCacheName("b", store(8), []int{0})
		assert.NotEqual(t, name, other)
	})
	t.Run("every choice of formats replaces the others of the same checkpoint", func(t *testing.T) {
		q6, pattern := expertCacheName("a", store(14), []int{0})
		q4, same := expertCacheName("a", store(12), []int{0})
		assert.NotEqual(t, q6, q4)
		assert.Equal(t, pattern, same)
		foreign, _ := expertCacheName("b", store(12), []int{0})
		for name, want := range map[string]bool{q6: true, q4: true, foreign: false} {
			match, err := filepath.Match(pattern, name)
			require.NoError(t, err)
			assert.Equal(t, want, match)
		}
	})
}

func TestNewExpertCacheFile(t *testing.T) {
	s := &expertStore{experts: 2, unitBytes: 4, geometry: []expertGeometry{{}}, stored: []expertLayout{{}}}
	path, _ := blockFile(t)
	t.Run("in the given directory", func(t *testing.T) {
		c := newExpertCacheFile("somewhere", path, s, []int{0})
		require.NotNil(t, c)
		assert.Equal(t, "somewhere", filepath.Dir(c.path))
	})
	t.Run("in the user's cache directory", func(t *testing.T) {
		dir, err := os.UserCacheDir()
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(dir, "gpuer", "expertcache"), filepath.Dir(newExpertCacheFile("", path, s, []int{0}).path))
	})
	t.Run("no checkpoint", func(t *testing.T) {
		assert.Nil(t, newExpertCacheFile("somewhere", path+"x", s, []int{0}))
	})
}

func TestExpertStore_cacheFile(t *testing.T) {
	t.Run("layers behind each other", func(t *testing.T) {
		g := testGeometry(t, 3, 3, 32, 32)
		c := (&expertStore{experts: 4, unitBytes: 1920, geometry: []expertGeometry{{}, g, g}}).cacheFile("p", []int{1, 2})
		assert.Equal(t, &expertCacheFile{path: "p", layers: []int{1, 2}, offsets: []int64{expertCacheHd, expertCacheHd + 7680, expertCacheHd + 15360},
			slotSize: 7680, unit: 1920, experts: 4}, c)
	})
}

func TestExpertCacheFile_header(t *testing.T) {
	t.Run("only a complete file is marked", func(t *testing.T) {
		c, _ := smallCache(t)
		h := c.header(false)
		assert.Len(t, h, expertCacheHd)
		assert.Equal(t, "GPUEXPC1", string(h[:8]))
		assert.Equal(t, uint64(c.slotSize), binary.LittleEndian.Uint64(h[8:]))
		assert.Zero(t, binary.LittleEndian.Uint32(h[32:]))
		assert.Equal(t, uint32(1), binary.LittleEndian.Uint32(c.header(true)[32:]))
	})
}

func TestExpertCacheFile_size(t *testing.T) {
	t.Run("header and layers", func(t *testing.T) {
		c, _ := smallCache(t)
		assert.Equal(t, int64(expertCacheHd+10*ioAlign), c.size())
	})
}

func TestExpertCacheFile_slotOf(t *testing.T) {
	t.Run("the number among the routed layers", func(t *testing.T) {
		c, _ := smallCache(t)
		assert.Equal(t, [2]int{0, 1}, [2]int{c.slotOf(1), c.slotOf(4)})
	})
}

func TestExpertCacheFile_valid(t *testing.T) {
	t.Run("a complete file", func(t *testing.T) {
		c, _ := writeSmallCache(t)
		assert.True(t, c.valid())
	})
	t.Run("no file", func(t *testing.T) {
		c, _ := smallCache(t)
		assert.False(t, c.valid())
	})
	for name, at := range map[string]int64{"another kind of file": 0, "another slab size": 8, "another unit": 16, "other experts": 24, "other layers": 28, "not complete": 32} {
		t.Run(name, func(t *testing.T) {
			c, _ := writeSmallCache(t)
			f, err := os.OpenFile(c.path, os.O_RDWR, 0)
			require.NoError(t, err)
			_, err = f.WriteAt([]byte{0xEE}, at)
			require.NoError(t, err)
			require.NoError(t, f.Close())
			assert.False(t, c.valid())
		})
	}
	t.Run("a cut file", func(t *testing.T) {
		c, _ := writeSmallCache(t)
		require.NoError(t, os.Truncate(c.path, c.size()-1))
		assert.False(t, c.valid())
	})
}

// FuzzExpertCacheFile_valid: only the exact header of a complete file is accepted.
func FuzzExpertCacheFile_valid(f *testing.F) {
	f.Add([]byte{}, uint16(0))
	f.Add([]byte{0xFF}, uint16(32))
	f.Fuzz(func(t *testing.T, change []byte, at uint16) {
		c := &expertCacheFile{path: filepath.Join(t.TempDir(), "c.bin"), layers: []int{0}, offsets: []int64{expertCacheHd, expertCacheHd + 8}, slotSize: 8, unit: 4, experts: 2}
		data := append(c.header(true), make([]byte, 8)...)
		want := string(data[:36])
		copy(data[int(at)%len(data):], change)
		require.NoError(t, os.WriteFile(c.path, data, 0o600))
		assert.Equal(t, string(data[:36]) == want, c.valid())
	})
}

func TestExpertCacheFile_createWriter(t *testing.T) {
	t.Run("takes the place of the files it replaces, and of no other", func(t *testing.T) {
		c, slabs := smallCache(t)
		dir := filepath.Dir(c.path)
		for _, name := range []string{"experts-converted-a-1.bin", "experts-converted-b-1.bin", "experts-1.bin"} {
			require.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o600))
		}
		c.path, c.replaces = filepath.Join(dir, "experts-converted-a-2.bin"), "experts-converted-a-*.bin"
		w := c.createWriter(false)
		require.NotNil(t, w)
		w.writeLayer(1, slabs[0])
		w.writeLayer(4, slabs[1])
		w.finish(false)
		assert.True(t, c.valid())
		files, err := filepath.Glob(filepath.Join(dir, "*"))
		require.NoError(t, err)
		for i := range files {
			files[i] = filepath.Base(files[i])
		}
		assert.Equal(t, []string{"experts-1.bin", "experts-converted-a-2.bin", "experts-converted-b-1.bin"}, files)
	})
	t.Run("no room on the disk", func(t *testing.T) {
		c, _ := smallCache(t)
		c.offsets[2] = 1 << 60
		assert.Nil(t, c.createWriter(true))
		assert.NoFileExists(t, c.path)
	})
	t.Run("a directory that cannot be made", func(t *testing.T) {
		c, _ := smallCache(t)
		path, _ := blockFile(t)
		c.path = filepath.Join(path, "below", "a.bin")
		assert.Nil(t, c.createWriter(false))
	})
}

func TestExpertCacheWriter_writeLayer(t *testing.T) {
	t.Run("without a file", func(t *testing.T) {
		assert.NotPanics(t, func() { (*expertCacheWriter)(nil).writeLayer(0, expertSlab{}) })
	})
	t.Run("each layer at its place", func(t *testing.T) {
		c, slabs := writeSmallCache(t)
		got, err := os.ReadFile(c.path)
		require.NoError(t, err)
		for i, slab := range slabs {
			assert.Equal(t, append(append([]byte{}, slab.hot...), slab.host...), got[c.offsets[i]:c.offsets[i+1]])
		}
	})
}

func TestExpertCacheWriter_write(t *testing.T) {
	t.Run("in pieces, until the file is closed", func(t *testing.T) {
		f, err := os.Create(filepath.Join(t.TempDir(), "f"))
		require.NoError(t, err)
		w := &expertCacheWriter{f: f}
		buf := make([]byte, 16<<20+5)
		buf[len(buf)-1] = 7
		require.NoError(t, w.write(buf, 3))
		require.NoError(t, f.Close())
		got, err := os.ReadFile(f.Name())
		require.NoError(t, err)
		assert.Len(t, got, len(buf)+3)
		assert.Equal(t, byte(7), got[len(got)-1])
		assert.Error(t, w.write(buf[:1], 0))
	})
}

func TestExpertCacheWriter_finish(t *testing.T) {
	t.Run("without a file", func(t *testing.T) { assert.NotPanics(t, func() { (*expertCacheWriter)(nil).finish(true) }) })
	t.Run("a missing layer removes it", func(t *testing.T) {
		c, slabs := smallCache(t)
		w := c.createWriter(false)
		require.NotNil(t, w)
		w.writeLayer(1, slabs[0])
		w.finish(true)
		assert.NoFileExists(t, c.path)
	})
	t.Run("a failed write removes it", func(t *testing.T) {
		c, slabs := smallCache(t)
		w := c.createWriter(false)
		require.NotNil(t, w)
		require.NoError(t, w.f.Close())
		w.writeLayer(1, slabs[0])
		w.writeLayer(4, slabs[1])
		w.finish(false)
		assert.NoFileExists(t, c.path)
	})
}

func TestExpertCacheWriter_abort(t *testing.T) {
	t.Run("removes the file", func(t *testing.T) {
		assert.NotPanics(t, (*expertCacheWriter)(nil).abort)
		c, slabs := smallCache(t)
		w := c.createWriter(false)
		require.NotNil(t, w)
		w.writeLayer(1, slabs[0])
		w.abort()
		assert.NoFileExists(t, c.path)
	})
}

func TestExpertCacheFile_readLayer(t *testing.T) {
	c, slabs := writeSmallCache(t)
	t.Run("whatever share of a layer goes to VRAM", func(t *testing.T) {
		want := append(append([]byte{}, slabs[1].hot...), slabs[1].host...)
		for hot := range 6 {
			got := alignedBytes(5 * ioAlign)
			require.NoError(t, c.readLayer(directReader(t, c.path), 4, expertSlab{unit: ioAlign, hot: got[:hot*ioAlign], host: got[hot*ioAlign:]}))
			assert.Equal(t, want, got)
		}
	})
	t.Run("a cut file", func(t *testing.T) {
		require.NoError(t, os.Truncate(c.path, c.size()-1))
		assert.Error(t, c.readLayer(directReader(t, c.path), 4, expertSlab{unit: ioAlign, host: alignedBytes(5 * ioAlign)}))
	})
}
