// Package weights adapts a GGUF checkpoint to the training engine: modelrunner's model description of it (formats.ModelConfig, the
// same parse inference uses) becomes an arch.Spec, and tensors become lazily dequantized Weights.
//
// The base model stays quantized in the memory-mapped file. A projection is
// dequantized a few hundred rows at a time inside the matmul and thrown away,
// so a 4-bit 27B model trains (LoRA) in the memory it needs to run.
package weights

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// GGUF is an open checkpoint. It implements arch.Weights.
type GGUF struct {
	R *gguf.Reader
}

// Open memory-maps a GGUF file.
func Open(path string) (*GGUF, error) {
	r, err := gguf.ParseFile(path)
	if err != nil {
		return nil, fmt.Errorf("load: %s: %w", path, err)
	}
	return &GGUF{R: r}, nil
}

// FromReader wraps an already parsed reader (tests build GGUFs in memory).
func FromReader(r *gguf.Reader) *GGUF { return &GGUF{R: r} }

// Close unmaps the file.
func (g *GGUF) Close() error { return g.R.Close() }

// Spec resolves the architecture preset for this checkpoint from modelrunner's model description of it (the same parse inference uses).
func (g *GGUF) Spec() (arch.Spec, error) {
	te, ok := g.R.Tensors()["token_embd.weight"]
	if !ok || len(te.Dims) != 2 {
		return arch.Spec{}, fmt.Errorf("weights: checkpoint has no 2-D token_embd.weight")
	}
	return SpecOf(g.R, intconv.To[int](te.Dims[1]))
}

// SpecOf resolves the architecture preset of a parsed GGUF with vocab embedding rows.
func SpecOf(r *gguf.Reader, vocab int) (arch.Spec, error) {
	h, err := r.Hadamard()
	if err != nil {
		return arch.Spec{}, err
	}
	return arch.FromConfig(gguf.NewGGUFExtractor(r).GetModelConfig(), h, vocab)
}

func (g *GGUF) Has(name string) bool { return g.R.HasTensor(name) }

func (g *GGUF) info(name string) (gguf.TensorInfo, error) {
	t, ok := g.R.Tensors()[name]
	if !ok {
		return t, fmt.Errorf("load: tensor %q not in checkpoint", name)
	}
	return t, nil
}

func (g *GGUF) Matrix(name string, out, in int) (ops.Weight, error) {
	return g.quant(name, out, in)
}

func (g *GGUF) Rows(name string, rows, dim int) (ops.RowSource, error) {
	return g.quant(name, rows, dim)
}

func (g *GGUF) quant(name string, out, in int) (*QWeight, error) {
	t, err := g.info(name)
	if err != nil {
		return nil, err
	}
	// GGUF lists dims fastest-first: [in, out] for a projection.
	if len(t.Dims) != 2 || intconv.To[int](t.Dims[0]) != in || intconv.To[int](t.Dims[1]) != out {
		return nil, fmt.Errorf("load: tensor %q has dims %v, want [%d %d] (in, out)", name, t.Dims, in, out)
	}
	if t.SizeInBytes%intconv.To[uint64](out) != 0 {
		return nil, fmt.Errorf("load: tensor %q: %d bytes do not split into %d rows", name, t.SizeInBytes, out)
	}
	w := &QWeight{name: name, typ: t.Type, out: out, in: in, rowBytes: intconv.To[int](t.SizeInBytes) / out, data: t.Data}
	// fail now, not mid-training, on a quantization the dequantizer lacks
	probe := make([]float32, in)
	if err := w.dequantRows(0, 1, probe); err != nil {
		return nil, err
	}
	return w, nil
}

func (g *GGUF) Vector(name string, n int, def float32) (*ops.Param, error) {
	if !g.R.HasTensor(name) {
		return nil, fmt.Errorf("load: tensor %q not in checkpoint", name)
	}
	v, err := g.R.GetTensorFloat32(name)
	if err != nil {
		return nil, fmt.Errorf("load: %s: %w", name, err)
	}
	if len(v) != n {
		return nil, fmt.Errorf("load: tensor %q has %d elements, want %d", name, len(v), n)
	}
	return &ops.Param{Name: name, W: tensor.FromData(v, n)}, nil
}

// NewQWeight wraps raw ggml-encoded bytes of an [out,in] matrix (row-major, rows of whole blocks) as a host weight, e.g. as the exact
// f32 reference of a device decode in tests. It fails on a type the dequantizer does not know.
func NewQWeight(name string, data []byte, ggmlType uint32, out, in int) (*QWeight, error) {
	if out < 1 || len(data)%out != 0 {
		return nil, fmt.Errorf("load: %d bytes do not split into %d rows", len(data), out)
	}
	w := &QWeight{name: name, typ: ggmlType, out: out, in: in, rowBytes: len(data) / out, data: data}
	probe := make([]float32, in)
	if err := w.dequantRows(0, 1, probe); err != nil {
		return nil, err
	}
	return w, nil
}

// QWeight is a quantized (or F16/BF16/F32) [out,in] matrix read straight from
// the mapped file. It implements both ops.Weight and ops.RowSource.
type QWeight struct {
	name     string
	typ      uint32
	out, in  int
	rowBytes int
	data     []byte
}

func (w *QWeight) Out() int  { return w.out }
func (w *QWeight) In() int   { return w.in }
func (w *QWeight) Rows() int { return w.out }
func (w *QWeight) Dim() int  { return w.in }

// Raw returns the on-disk bytes and ggml type, for backends that upload the
// quantized tensor to a device.
func (w *QWeight) Raw() ([]byte, uint32) { return w.data, w.typ }

// dequantRows decodes rows [lo,hi) into dst (len >= (hi-lo)*in).
func (w *QWeight) dequantRows(lo, hi int, dst []float32) error {
	n := (hi - lo) * w.in
	src := w.data[lo*w.rowBytes : hi*w.rowBytes]
	b := unsafeBytes(dst[:n])
	return formats.DequantizeTensor(formats.TensorInfo{
		Name: w.name, Dims: []uint64{intconv.To[uint64](w.in), intconv.To[uint64](hi - lo)}, Type: w.typ,
		Data: src, SizeInBytes: uint64(len(src)),
	}, b)
}

// Row implements ops.RowSource.
func (w *QWeight) Row(i int, dst []float32) {
	if err := w.dequantRows(i, i+1, dst); err != nil {
		panic(fmt.Sprintf("load: %s row %d: %v", w.name, i, err))
	}
}

// chunkRows picks how many rows to dequantize at once (about 16 MB of float32).
func (w *QWeight) chunkRows() int {
	r := (4 << 20) / w.in
	if r < 1 {
		r = 1
	}
	if r > w.out {
		r = w.out
	}
	return r
}

func (w *QWeight) MulT(x []float32, m int, y []float32) {
	cr := w.chunkRows()
	wf := make([]float32, cr*w.in)
	tmp := make([]float32, m*cr)
	for lo := 0; lo < w.out; lo += cr {
		hi := lo + cr
		if hi > w.out {
			hi = w.out
		}
		n := hi - lo
		w.mustDequant(lo, hi, wf)
		ops.GemmNT(tmp[:m*n], x, wf[:n*w.in], m, n, w.in, false)
		for i := 0; i < m; i++ {
			copy(y[i*w.out+lo:i*w.out+hi], tmp[i*n:(i+1)*n])
		}
	}
}

func (w *QWeight) MulBack(dy []float32, m int, dx []float32) {
	clear(dx[:m*w.in])
	cr := w.chunkRows()
	wf := make([]float32, cr*w.in)
	blk := make([]float32, m*cr)
	for lo := 0; lo < w.out; lo += cr {
		hi := lo + cr
		if hi > w.out {
			hi = w.out
		}
		n := hi - lo
		w.mustDequant(lo, hi, wf)
		for i := 0; i < m; i++ {
			copy(blk[i*n:(i+1)*n], dy[i*w.out+lo:i*w.out+hi])
		}
		ops.GemmNN(dx, blk[:m*n], wf[:n*w.in], m, w.in, n, true)
	}
}

func (w *QWeight) mustDequant(lo, hi int, dst []float32) {
	if err := w.dequantRows(lo, hi, dst); err != nil {
		panic(fmt.Sprintf("load: %s rows [%d,%d): %v", w.name, lo, hi, err))
	}
}

// ExpertStack is a stacked expert tensor ("blk.3.ffn_gate_exps.weight": N matrices of [out,in] one behind the other) as raw bytes of the
// mapped file, for backends that upload or stream whole layers of experts.
type ExpertStack struct {
	Raw         []byte
	Type        uint32
	N, Out, In  int
	BytesPerExp int
}

// ExpertStack looks up a stacked expert tensor.
func (g *GGUF) ExpertStack(name string, n, out, in int) (*ExpertStack, error) {
	t, err := g.info(name)
	if err != nil {
		return nil, err
	}
	// GGUF dims, fastest first: [in, out, n]
	if len(t.Dims) != 3 || intconv.To[int](t.Dims[0]) != in || intconv.To[int](t.Dims[1]) != out || intconv.To[int](t.Dims[2]) != n {
		return nil, fmt.Errorf("load: tensor %q has dims %v, want [%d %d %d] (in, out, experts)", name, t.Dims, in, out, n)
	}
	if t.SizeInBytes%intconv.To[uint64](n*out) != 0 {
		return nil, fmt.Errorf("load: tensor %q: %d bytes do not split into %d experts of %d rows", name, t.SizeInBytes, n, out)
	}
	return &ExpertStack{Raw: t.Data, Type: t.Type, N: n, Out: out, In: in, BytesPerExp: intconv.To[int](t.SizeInBytes) / n}, nil
}

// Experts implements arch.ExpertWeights with host-side (lazily dequantized) views of the stacked tensor.
func (g *GGUF) Experts(name string, n, out, in int) ([]ops.Weight, error) {
	st, err := g.ExpertStack(name, n, out, in)
	if err != nil {
		return nil, err
	}
	rowBytes := st.BytesPerExp / out
	ws := make([]ops.Weight, n)
	for e := range ws {
		ws[e] = &QWeight{name: name, typ: st.Type, out: out, in: in, rowBytes: rowBytes, data: st.Raw[e*st.BytesPerExp : (e+1)*st.BytesPerExp]}
	}
	// fail now on a quantization the dequantizer lacks
	probe := make([]float32, in)
	if err := ws[0].(*QWeight).dequantRows(0, 1, probe); err != nil {
		return nil, err
	}
	return ws, nil
}
