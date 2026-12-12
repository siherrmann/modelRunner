package mmproj

import (
	"fmt"
	"sort"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
)

// Rule maps one canonical tensor name onto the mmproj file's own storage.
//
// "Canonical" means whatever naming a tower's existing loader already asks
// for -- in practice the HuggingFace safetensors names, because that is
// what the loaders in this repo were written and numerically validated
// against. Keeping the canonical side fixed is the whole trick: a tower
// gains mmproj support by contributing a table, not by growing a second
// loading path alongside its first one.
//
// Both Canonical and Stored may contain exactly one %d, which Mapping
// substitutes with the block index for per-block rules.
type Rule struct {
	Canonical string

	// Stored names the source tensor(s) in the mmproj file. One name is
	// the overwhelmingly common case (a pure rename). Several are for the
	// tensors one format splits and the other does not -- a combined
	// qkv projection against three separate q/k/v tensors, say.
	Stored []string

	// Transform, when non-nil, rewrites the concatenated source elements
	// into the canonical layout. dims carries each source's ggml
	// dimensions (see File.TensorDims for the reversed-order convention).
	// A nil Transform means the stored bytes are already in canonical
	// layout, which is true for all but a handful of tensors.
	Transform func(srcs [][]float32, dims [][]uint64) ([]float32, error)

	// Optional marks a tensor whose absence is legitimate rather than an
	// error -- a calibration scalar a given checkpoint does not carry, an
	// affine step it disables. GetTensorFloat32 reports a missing optional
	// tensor the same way a provider without it would: an error the caller
	// is expected to treat as "not present".
	Optional bool

	// RawConcat marks a multi-source rule whose Transform is a plain row-wise concatenation (Concat): GetRawTensor then returns the sources'
	// bytes joined as the file stores them (all sources must have the same tensor type and row width).
	RawConcat bool
}

// Mapping is one architecture's complete canonical->stored table for one
// mmproj tower.
type Mapping struct {
	// Name identifies the mapping in error messages, e.g. "gemma4v".
	Name string

	// Global holds rules with no block index.
	Global []Rule

	// Block holds rules applied once per block; both name patterns must
	// contain a %d.
	Block []Rule

	// Blocks is how many times to expand Block. Zero means "ask the file",
	// via File.BlockCount(Modality).
	Blocks int

	// Modality says which tower this mapping describes. The zero value is
	// Vision, which is what every mapping here is today; it is explicit
	// rather than assumed because an mmproj can carry two towers at once
	// (gemma-4-E4B's carries gemma4v and gemma4a), and deriving the block
	// count from the wrong one would silently build a short mapping.
	Modality Modality
}

// TODO: add comment
func (m Mapping) modality() Modality {
	if m.Modality == AUDIO {
		return AUDIO
	}
	return VISION
}

// Source is the minimal tensor store a Mapping can be applied over: the
// same three methods core.TensorFloat32Provider defines (matched
// structurally, since formats/ deliberately does not import core).
//
// A Mapping is deliberately NOT tied to *File. An mmproj GGUF is the
// motivating source, but the same rename-and-assemble table is exactly what
// a test fixture holding raw tensors in a map needs, and what a future
// non-GGUF companion checkpoint would need. Anything that can answer these
// three questions can be mapped.
type Source interface {
	HasTensor(name string) bool
	TensorNames() []string
	GetTensorFloat32(name string) ([]float32, error)
}

// dimsSource is an optional upgrade: a source that can also report a
// tensor's stored dimensions, which Rule.Transform receives. A source
// without it simply passes nil dims, which every Transform here tolerates.
type dimsSource interface {
	TensorDims(name string) ([]uint64, bool)
}

// Provider presents a Source under a Mapping's canonical names. It
// satisfies the same three-method provider interface the safetensors and
// GGUF readers do, so it can be handed straight to a tower loader in place
// of a safetensors reader.
type Provider struct {
	src     Source
	file    *File // non-nil only when built from a File; for ReleasePageCache
	mapping Mapping
	rules   map[string]Rule // canonical name -> resolved rule
	names   []string        // sorted canonical names, for TensorNames
}

// TODO: add comment
func (f *File) Provider(m Mapping) (*Provider, error) {
	if f == nil {
		return nil, fmt.Errorf("mmproj: Provider on a nil File")
	}
	if m.Blocks == 0 {
		m.Blocks = f.BlockCount(m.modality())
	}
	p, err := NewProvider(f.Reader(), m)
	if err != nil {
		return nil, err
	}
	p.file = f
	return p, nil
}

// TODO: add comment
func NewProvider(src Source, m Mapping) (*Provider, error) {
	if src == nil {
		return nil, fmt.Errorf("mmproj: NewProvider with a nil Source")
	}
	blocks := m.Blocks
	if blocks == 0 {
		blocks = countBlocks(src, m.modality())
	}

	p := &Provider{src: src, mapping: m, rules: make(map[string]Rule)}

	add := func(r Rule, canonical string, stored []string) error {
		r.Canonical, r.Stored = canonical, stored
		for _, s := range stored {
			if !src.HasTensor(s) {
				if r.Optional {
					return nil
				}
				return fmt.Errorf("mmproj mapping %q: %q maps to %q, which this source does not contain", m.Name, canonical, s)
			}
		}
		p.rules[canonical] = r
		return nil
	}

	for _, r := range m.Global {
		if err := add(r, r.Canonical, r.Stored); err != nil {
			return nil, err
		}
	}
	for b := 0; b < blocks; b++ {
		for _, r := range m.Block {
			stored := make([]string, len(r.Stored))
			for i, s := range r.Stored {
				stored[i] = fmt.Sprintf(s, b)
			}
			if err := add(r, fmt.Sprintf(r.Canonical, b), stored); err != nil {
				return nil, err
			}
		}
	}

	p.names = make([]string, 0, len(p.rules))
	for n := range p.rules {
		p.names = append(p.names, n)
	}
	sort.Strings(p.names)
	return p, nil
}

// TODO: add comment
func (p *Provider) HasTensor(name string) bool {
	if p == nil {
		return false
	}
	_, ok := p.rules[name]
	return ok
}

// TODO: add comment
func (p *Provider) TensorNames() []string {
	if p == nil {
		return nil
	}
	out := make([]string, len(p.names))
	copy(out, p.names)
	return out
}

// TODO: add comment
func (p *Provider) GetTensorFloat32(name string) ([]float32, error) {
	if p == nil {
		return nil, fmt.Errorf("mmproj: GetTensorFloat32 on a nil Provider")
	}
	r, ok := p.rules[name]
	if !ok {
		return nil, fmt.Errorf("mmproj mapping %q: no rule for tensor %q (mapped names: %d)", p.mapping.Name, name, len(p.names))
	}

	dimsOf, hasDims := p.src.(dimsSource)
	srcs := make([][]float32, len(r.Stored))
	dims := make([][]uint64, len(r.Stored))
	for i, s := range r.Stored {
		f, err := p.src.GetTensorFloat32(s)
		if err != nil {
			return nil, fmt.Errorf("mmproj mapping %q: reading %q (for canonical %q): %w", p.mapping.Name, s, name, err)
		}
		srcs[i] = f
		if hasDims {
			dims[i], _ = dimsOf.TensorDims(s)
		}
	}

	if r.Transform == nil {
		if len(srcs) != 1 {
			return nil, fmt.Errorf("mmproj mapping %q: %q names %d source tensors but has no Transform to combine them", p.mapping.Name, name, len(srcs))
		}
		return srcs[0], nil
	}
	out, err := r.Transform(srcs, dims)
	if err != nil {
		return nil, fmt.Errorf("mmproj mapping %q: transforming %q (from %s): %w", p.mapping.Name, name, strings.Join(r.Stored, ", "), err)
	}
	return out, nil
}

// TODO: add comment
func (p *Provider) File() *File {
	if p == nil {
		return nil
	}
	return p.file
}

// TODO: add comment
func (p *Provider) ReleasePageCache() error {
	if p == nil || p.file == nil {
		return nil
	}
	return p.file.ReleasePageCache()
}

// TODO: add comment
func TransposeInner(outer int, storedAxes []int, perm []int) func([][]float32, [][]uint64) ([]float32, error) {
	return func(srcs [][]float32, _ [][]uint64) ([]float32, error) {
		if len(srcs) != 1 {
			return nil, fmt.Errorf("TransposeInner: expected 1 source tensor, got %d", len(srcs))
		}
		if len(storedAxes) != len(perm) {
			return nil, fmt.Errorf("TransposeInner: %d stored axes against a %d-element permutation", len(storedAxes), len(perm))
		}
		src := srcs[0]
		inner := 1
		for _, a := range storedAxes {
			inner *= a
		}
		if len(src) != outer*inner {
			return nil, fmt.Errorf("TransposeInner: source has %d elements, expected outer=%d * inner=%d = %d", len(src), outer, inner, outer*inner)
		}

		storedStride := make([]int, len(storedAxes))
		acc := 1
		for i := len(storedAxes) - 1; i >= 0; i-- {
			storedStride[i] = acc
			acc *= storedAxes[i]
		}
		canonExtent := make([]int, len(perm))
		for i, p := range perm {
			if p < 0 || p >= len(storedAxes) {
				return nil, fmt.Errorf("TransposeInner: permutation entry %d is out of range for %d stored axes", p, len(storedAxes))
			}
			canonExtent[i] = storedAxes[p]
		}

		out := make([]float32, len(src))
		idx := make([]int, len(perm))
		for o := 0; o < outer; o++ {
			base := o * inner
			for flat := 0; flat < inner; flat++ {
				rem := flat
				for i := len(canonExtent) - 1; i >= 0; i-- {
					idx[i] = rem % canonExtent[i]
					rem /= canonExtent[i]
				}
				srcOff := 0
				for i, p := range perm {
					srcOff += idx[i] * storedStride[p]
				}
				out[base+flat] = src[base+srcOff]
			}
		}
		return out, nil
	}
}

// TODO: add comment
func Concat() func([][]float32, [][]uint64) ([]float32, error) {
	return func(srcs [][]float32, _ [][]uint64) ([]float32, error) {
		n := 0
		for _, s := range srcs {
			n += len(s)
		}
		out := make([]float32, 0, n)
		for _, s := range srcs {
			out = append(out, s...)
		}
		return out, nil
	}
}

// TODO: add comment
func countBlocks(src Source, m Modality) int {
	prefix := m.tensorPrefix() + "blk."
	highest := -1
	for _, n := range src.TensorNames() {
		if !strings.HasPrefix(n, prefix) {
			continue
		}
		rest := n[len(prefix):]
		dot := strings.IndexByte(rest, '.')
		if dot <= 0 {
			continue
		}
		var idx int
		if _, err := fmt.Sscanf(rest[:dot], "%d", &idx); err != nil {
			continue
		}
		if idx > highest {
			highest = idx
		}
	}
	return highest + 1
}

// GetRawTensor returns a mapped tensor as the file stores it, for a loader that puts it in device memory in its stored format (the
// weight-format rule, core/weightFormat.go): the bytes, ggml type and dimensions (GGUF order, innermost first, so rowMajor is false). It
// answers for a rule that is a pure rename (one source, no Transform) and for a RawConcat rule; for every other rule, and for a source
// that is not a GGUF reader, ok is false and the caller reads GetTensorFloat32.
func (p *Provider) GetRawTensor(name string) (info formats.TensorInfo, rowMajor bool, ok bool) {
	if p == nil {
		return formats.TensorInfo{}, false, false
	}
	r, found := p.rules[name]
	rd, isGGUF := p.src.(*gguf.Reader)
	if !found || !isGGUF {
		return formats.TensorInfo{}, false, false
	}
	ts := rd.Tensors()
	switch {
	case r.Transform == nil && len(r.Stored) == 1:
		ti, has := ts[r.Stored[0]]
		if !has || len(ti.Data) == 0 {
			return formats.TensorInfo{}, false, false
		}
		return formats.TensorInfo{Name: name, Dims: ti.Dims, Type: ti.Type, Data: ti.Data, SizeInBytes: ti.SizeInBytes}, false, true
	case r.RawConcat && len(r.Stored) > 1:
		var data []byte
		var rows uint64
		var first gguf.TensorInfo
		for i, s := range r.Stored {
			ti, has := ts[s]
			if !has || len(ti.Data) == 0 || len(ti.Dims) != 2 {
				return formats.TensorInfo{}, false, false
			}
			if i == 0 {
				first = ti
			} else if ti.Type != first.Type || ti.Dims[0] != first.Dims[0] {
				return formats.TensorInfo{}, false, false
			}
			data = append(data, ti.Data...)
			rows += ti.Dims[1]
		}
		return formats.TensorInfo{Name: name, Dims: []uint64{first.Dims[0], rows}, Type: first.Type, Data: data, SizeInBytes: uint64(len(data))}, false, true
	}
	return formats.TensorInfo{}, false, false
}
