package audio

import (
	"crypto/sha256"
	"fmt"
	"os"
)

// Clip is a decoded recording, the way a message carries it to a model.
type Clip struct {
	PCM        []float32 // mono, at SampleRate
	SampleRate int
	Hash       [32]byte // of the file: equal clips have equal embeddings
}

// NewClip decodes a WAV or MP3 file.
func NewClip(data []byte) (*Clip, error) {
	pcm, rate, err := DecodeAudio(data)
	if err != nil {
		return nil, fmt.Errorf("audio: %w", err)
	}
	if len(pcm) == 0 || rate <= 0 {
		return nil, fmt.Errorf("audio: the recording is empty")
	}
	return &Clip{PCM: pcm, SampleRate: rate, Hash: sha256.Sum256(data)}, nil
}

// OpenClip reads a recording from a file, see NewClip.
func OpenClip(path string) (*Clip, error) {
	data, err := os.ReadFile(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, fmt.Errorf("audio: %w", err)
	}
	return NewClip(data)
}
