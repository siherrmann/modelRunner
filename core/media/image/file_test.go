package image

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// encoded is a 5x3 image as a PNG and as a JPEG file.
func encoded(t *testing.T) map[string][]byte {
	t.Helper()
	var p, j bytes.Buffer
	img := image.NewRGBA(image.Rect(0, 0, 5, 3))
	require.NoError(t, png.Encode(&p, img))
	require.NoError(t, jpeg.Encode(&j, img, nil))
	return map[string][]byte{"image/png": p.Bytes(), "image/jpeg": j.Bytes()}
}

func TestNewFile(t *testing.T) {
	for typ, data := range encoded(t) {
		t.Run(typ, func(t *testing.T) {
			f, err := NewFile(data)
			require.NoError(t, err)
			assert.Equal(t, &File{Data: data, Type: typ, Width: 5, Height: 3, Hash: sha256.Sum256(data)}, f)
		})
	}
	t.Run("something else", func(t *testing.T) {
		_, err := NewFile([]byte("<svg onload=x>"))
		assert.ErrorContains(t, err, "want a PNG or JPEG file")
		_, err = NewFile(nil)
		assert.Error(t, err)
	})
	t.Run("a broken header", func(t *testing.T) {
		_, err := NewFile(encoded(t)["image/png"][:12])
		assert.ErrorContains(t, err, "reading the png header")
	})
	t.Run("a small file that unpacks to a huge image", func(t *testing.T) {
		data := bytes.Clone(encoded(t)["image/png"])
		binary.BigEndian.PutUint32(data[16:], 1<<16) // the width in the header chunk
		binary.BigEndian.PutUint32(data[20:], 1<<11)
		binary.BigEndian.PutUint32(data[29:], crc32.ChecksumIEEE(data[12:29]))
		_, err := NewFile(data)
		assert.ErrorContains(t, err, "at most 64 million")
	})
}

func TestOpenFile(t *testing.T) {
	t.Run("a file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "x.png")
		require.NoError(t, os.WriteFile(path, encoded(t)["image/png"], 0o644))
		f, err := OpenFile(path)
		require.NoError(t, err)
		assert.Equal(t, 5, f.Width)
	})
	t.Run("no file", func(t *testing.T) {
		_, err := OpenFile(filepath.Join(t.TempDir(), "none.png"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
}

func TestFile_Decode(t *testing.T) {
	for typ, data := range encoded(t) {
		t.Run(typ, func(t *testing.T) {
			f, err := NewFile(data)
			require.NoError(t, err)
			img, err := f.Decode()
			require.NoError(t, err)
			assert.Equal(t, []int{3, 3, 5}, []int{img.Channels, img.Height, img.Width})
		})
	}
	t.Run("cut off behind the header", func(t *testing.T) {
		data := encoded(t)["image/png"]
		f, err := NewFile(data[:40])
		require.NoError(t, err)
		_, err = f.Decode()
		assert.Error(t, err)
	})
}

func FuzzNewFile(f *testing.F) {
	f.Add([]byte("\x89PNG\r\n\x1a\n"))
	f.Add([]byte("\xff\xd8\xff"))
	f.Fuzz(func(t *testing.T, data []byte) {
		file, err := NewFile(data)
		if err != nil {
			return
		}
		assert.LessOrEqual(t, file.Width*file.Height, MAX_FILE_PIXELS)
		if file.Width*file.Height < 1<<20 {
			_, _ = file.Decode()
		}
	})
}
