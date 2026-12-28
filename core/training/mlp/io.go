package mlp

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/model"
)

// The model file is a standard safetensors file (8-byte little-endian header length, JSON
// header, raw little-endian F32 data): tensors layers.<l>.weight [in, out], layers.<l>.bias
// [out], norm.mean and norm.std [inputs]; the spec and Meta live in "__metadata__".

type stEntry struct {
	Dtype   string   `json:"dtype"`
	Shape   []int    `json:"shape"`
	Offsets [2]int64 `json:"data_offsets"`
}

// Save writes m as safetensors.
func (m *MLP) Save(path string) error {
	spec, err := json.Marshal(m.Spec)
	if err != nil {
		return err
	}
	meta := map[string]string{"format": "modelrunner.train.mlp/1", "spec": string(spec)}
	for k, v := range m.Meta {
		meta["meta."+k] = v
	}
	type named struct {
		name  string
		shape []int
		data  []float32
	}
	d := m.Spec.Dims()
	var ts []named
	for l := range m.W {
		ts = append(ts, named{"layers." + strconv.Itoa(l) + ".weight", []int{d[l], d[l+1]}, m.W[l]},
			named{"layers." + strconv.Itoa(l) + ".bias", []int{d[l+1]}, m.B[l]})
	}
	ts = append(ts, named{"norm.mean", []int{m.Spec.Inputs}, m.Mean}, named{"norm.std", []int{m.Spec.Inputs}, m.Std})
	header := map[string]interface{}{"__metadata__": meta}
	var off int64
	for _, t := range ts {
		n := int64(len(t.data)) * 4
		header[t.name] = stEntry{Dtype: "F32", Shape: t.shape, Offsets: [2]int64{off, off + n}}
		off += n
	}
	hb, err := json.Marshal(header)
	if err != nil {
		return err
	}
	for len(hb)%8 != 0 { // keep data 8-byte aligned, as the format recommends
		hb = append(hb, ' ')
	}
	buf := make([]byte, 8, 8+len(hb)+int(off))
	binary.LittleEndian.PutUint64(buf, uint64(len(hb)))
	buf = append(buf, hb...)
	for _, t := range ts {
		for _, v := range t.data {
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
		}
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, buf, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// LoadMLP reads a model written by Save.
func LoadMLP(path string) (*MLP, error) {
	b, err := os.ReadFile(path) // #nosec G304 -- model path chosen by the caller
	if err != nil {
		return nil, err
	}
	if len(b) < 8 {
		return nil, fmt.Errorf("%s: too short for safetensors", path)
	}
	hl := binary.LittleEndian.Uint64(b[:8])
	if hl > intconv.To[uint64](len(b)-8) {
		return nil, fmt.Errorf("%s: header length %d exceeds file", path, hl)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b[8:8+hl], &raw); err != nil {
		return nil, fmt.Errorf("%s: header: %w", path, err)
	}
	data := b[8+hl:]
	var meta map[string]string
	if err := json.Unmarshal(raw["__metadata__"], &meta); err != nil {
		return nil, fmt.Errorf("%s: metadata: %w", path, err)
	}
	if meta["format"] != "modelrunner.train.mlp/1" {
		return nil, fmt.Errorf("%s: not a modelrunner MLP (format %q)", path, meta["format"])
	}
	var spec model.TabularSpec
	if err := json.Unmarshal([]byte(meta["spec"]), &spec); err != nil {
		return nil, fmt.Errorf("%s: spec: %w", path, err)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	read := func(name string, n int) ([]float32, error) {
		var e stEntry
		if err := json.Unmarshal(raw[name], &e); err != nil {
			return nil, fmt.Errorf("%s: tensor %s missing", path, name)
		}
		if e.Dtype != "F32" || e.Offsets[1]-e.Offsets[0] != int64(n)*4 || e.Offsets[0] < 0 || e.Offsets[1] > int64(len(data)) {
			return nil, fmt.Errorf("%s: tensor %s has dtype %s / wrong size", path, name, e.Dtype)
		}
		out := make([]float32, n)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[e.Offsets[0]+int64(i)*4:]))
		}
		return out, nil
	}
	m := &MLP{Spec: spec, Meta: map[string]string{}}
	d := spec.Dims()
	for l := 0; l+1 < len(d); l++ {
		w, err := read("layers."+strconv.Itoa(l)+".weight", d[l]*d[l+1])
		if err != nil {
			return nil, err
		}
		bb, err := read("layers."+strconv.Itoa(l)+".bias", d[l+1])
		if err != nil {
			return nil, err
		}
		m.W, m.B = append(m.W, w), append(m.B, bb)
	}
	if m.Mean, err = read("norm.mean", spec.Inputs); err != nil {
		return nil, err
	}
	if m.Std, err = read("norm.std", spec.Inputs); err != nil {
		return nil, err
	}
	keys := make([]string, 0, len(meta))
	for k := range meta {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if len(k) > 5 && k[:5] == "meta." {
			m.Meta[k[5:]] = meta[k]
		}
	}
	return m, nil
}
