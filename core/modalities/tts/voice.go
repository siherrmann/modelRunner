package tts

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/intconv"
)

const (
	DEFAULT_VOICE = "peter_yearsley" // TODO: add info
)

// DefaultVoice is the voice this package speaks with when a caller names
// none.
//
// peter_yearsley rather than the reference implementation's own default
// (alba): both sound fine, but this one comes from kyutai/tts-voices'
// voice-zero set, which is CC0 -- public-domain dedication, no attribution
// obligation of any kind. alba is CC BY 4.0, which is perfectly usable but
// makes shipping a build a legal-notice question rather than a no-op.
//
// Two of the checkpoint's 26 voices (cosette, from Expresso, and jean,
// from EARS) are CC BY-NC 4.0 -- NON-COMMERCIAL ONLY. They are not
// special-cased anywhere in this package: a caller may name them, and
// whoever ships the result owns that choice. The twelve VCTK-derived
// voices are CC BY 4.0, and need attribution.

// Voice is a speaker: a prefilled KV cache for the flow LM's attention
// layers, not an embedding vector.
//
// The model is conditioned on a speaker by starting generation with these
// keys and values already in the cache and the position offset already
// advanced past them, so the first token the LM ever attends over is the
// tail of somebody's voice. That is also why a voice file is megabytes
// rather than kilobytes, and why encoding a NEW voice needs Mimi's
// encoder (which LoadWeights does not even upload) while USING one needs
// nothing but this file.
//
// PrefixLen is PER VOICE and must be read from the file, never assumed:
// peter_yearsley is 76 positions, alba is 126. Hardcoding either produces
// a cache whose contents and whose offset disagree, which is not an error
// -- it is an attention window sliding over the wrong region and speech
// in a voice that is nobody's.
type Voice struct {
	Name string
	// K and V are per layer, each PrefixLen*numHeads*headDim floats in
	// [position, head, dim] order -- the reference's own [T, H, D]
	// in-memory layout, so the upload is a straight copy.
	K, V      [][]float32
	PrefixLen int
	NumHeads  int
	HeadDim   int
}

// TODO: add comment
func LoadVoice(path, name string, cfg Config) (*Voice, error) {
	if fi, err := os.Stat(path); err == nil && fi.IsDir() {
		if name == "" {
			name = DEFAULT_VOICE
		}
		path = filepath.Join(path, name+".safetensors")
	}
	if name == "" {
		name = strings.TrimSuffix(filepath.Base(path), ".safetensors")
	}
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("tts: voice %q: %w", name, err)
	}

	r, err := safetensors.ParseFile(path)
	if err != nil {
		return nil, fmt.Errorf("tts: parsing voice %q: %w", name, err)
	}
	defer r.Close()

	v := &Voice{
		Name:     name,
		K:        make([][]float32, cfg.NumLayers),
		V:        make([][]float32, cfg.NumLayers),
		NumHeads: cfg.NumHeads,
		HeadDim:  cfg.HeadDim(),
	}

	for l := 0; l < cfg.NumLayers; l++ {
		cacheName := fmt.Sprintf("transformer.layers.%d.self_attn/cache", l)
		offName := fmt.Sprintf("transformer.layers.%d.self_attn/offset", l)

		info, ok := r.GetTensorInfo(cacheName)
		if !ok {
			return nil, fmt.Errorf("tts: voice %q is missing %s (has: %s)", name, cacheName, strings.Join(sortedNames(r), ", "))
		}
		if len(info.Dims) != 5 || info.Dims[0] != 2 || info.Dims[1] != 1 {
			return nil, fmt.Errorf("tts: voice %q layer %d cache has shape %v, want [2, 1, T, heads, headDim]", name, l, info.Dims)
		}
		prefix := intconv.To[int](info.Dims[2])
		if got, want := intconv.To[int](info.Dims[3]), cfg.NumHeads; got != want {
			return nil, fmt.Errorf("tts: voice %q layer %d has %d heads, model has %d", name, l, got, want)
		}
		if got, want := intconv.To[int](info.Dims[4]), cfg.HeadDim(); got != want {
			return nil, fmt.Errorf("tts: voice %q layer %d has head dim %d, model has %d", name, l, got, want)
		}

		offset, err := readInt64Tensor(r, offName)
		if err != nil {
			return nil, fmt.Errorf("tts: voice %q layer %d: %w", name, l, err)
		}
		if offset < 0 || offset > prefix {
			return nil, fmt.Errorf("tts: voice %q layer %d has offset %d outside its %d cached positions", name, l, offset, prefix)
		}
		if l == 0 {
			v.PrefixLen = offset
		} else if offset != v.PrefixLen {
			return nil, fmt.Errorf("tts: voice %q layer %d has offset %d but layer 0 has %d", name, l, offset, v.PrefixLen)
		}

		flat, err := r.GetTensorFloat32(cacheName)
		if err != nil {
			return nil, fmt.Errorf("tts: voice %q reading %s: %w", name, cacheName, err)
		}
		perHalf := prefix * cfg.NumHeads * cfg.HeadDim()
		if len(flat) != 2*perHalf {
			return nil, fmt.Errorf("tts: voice %q layer %d cache has %d floats, want %d", name, l, len(flat), 2*perHalf)
		}
		keep := v.PrefixLen * cfg.NumHeads * cfg.HeadDim()
		v.K[l] = append([]float32(nil), flat[:keep]...)
		v.V[l] = append([]float32(nil), flat[perHalf:perHalf+keep]...)
	}

	if v.PrefixLen == 0 {
		return nil, fmt.Errorf("tts: voice %q has an empty cache", name)
	}
	return v, nil
}

// TODO: add comment
func readInt64Tensor(r *safetensors.Reader, name string) (int, error) {
	info, ok := r.GetTensorInfo(name)
	if !ok {
		return 0, fmt.Errorf("missing %s", name)
	}
	if len(info.Data) < 8 {
		return 0, fmt.Errorf("%s holds %d bytes, want at least 8", name, len(info.Data))
	}
	return int(int64(binary.LittleEndian.Uint64(info.Data[:8]))), nil
}

func sortedNames(r *safetensors.Reader) []string {
	n := r.TensorNames()
	sort.Strings(n)
	if len(n) > 6 {
		n = append(n[:6:6], "...")
	}
	return n
}

// TODO: add comment
func ListVoices(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("tts: listing voices in %q: %w", dir, err)
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".safetensors") {
			continue
		}
		out = append(out, strings.TrimSuffix(e.Name(), ".safetensors"))
	}
	sort.Strings(out)
	return out, nil
}
