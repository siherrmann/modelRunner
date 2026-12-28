package image

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"image"
	_ "image/jpeg" // for the size of a JPEG file; its pixels come from jpegExact.go
	"net/http"
	"os"
	"strings"
)

// MAX_FILE_PIXELS bounds what a compressed image may unpack to: a few kilobytes can name a picture that fills the memory.
const MAX_FILE_PIXELS = 64 << 20

// File is an image file in memory, the way a message carries it to a model.
type File struct {
	Data          []byte
	Type          string // media type, "image/png" or "image/jpeg"
	Width, Height int
	Hash          [32]byte // of Data: equal images have equal embeddings
}

// NewFile checks that data is a PNG or JPEG image of a size a model can take. It does not decode the pixels.
func NewFile(data []byte) (*File, error) {
	typ := http.DetectContentType(data)
	if typ != "image/png" && typ != "image/jpeg" {
		return nil, fmt.Errorf("image: want a PNG or JPEG file, got %s", typ)
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("image: reading the %s header: %w", strings.TrimPrefix(typ, "image/"), err)
	}
	if cfg.Width <= 0 || cfg.Height <= 0 || cfg.Width > MAX_FILE_PIXELS/cfg.Height {
		return nil, fmt.Errorf("image: %dx%d pixels, at most %d million are allowed", cfg.Width, cfg.Height, MAX_FILE_PIXELS>>20)
	}
	return &File{Data: data, Type: typ, Width: cfg.Width, Height: cfg.Height, Hash: sha256.Sum256(data)}, nil
}

// OpenFile reads an image file, see NewFile.
func OpenFile(path string) (*File, error) {
	data, err := os.ReadFile(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, fmt.Errorf("image: %w", err)
	}
	return NewFile(data)
}

// Decode unpacks the pixels, see Decode.
func (f *File) Decode() (*ImageTensor, error) { return Decode(f.Data) }
