package diffusion

import (
	"fmt"
	"sort"
	"strings"

	"github.com/siherrmann/gpuer/backend"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
)

// ggufInfoProvider lets a GGUF reader report the shape of a tensor without
// reading it, which the lazy weight upload needs to size the weight pool.
type ggufInfoProvider struct{ *gguf.Reader }

func (p ggufInfoProvider) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	t, ok := p.Tensors()[name]
	return formats.TensorInfo{Name: t.Name, Dims: t.Dims, Type: t.Type, Offset: t.Offset, Data: t.Data, SizeInBytes: t.SizeInBytes}, ok
}

// ggmlQuant maps a ggml tensor type to the quantisation the compiled GEMM
// kernels read. native reports a block-quantised encoding that is uploaded
// byte for byte; the float encodings are converted to float32 on upload.
func ggmlQuant(t uint32) (q gprogram.VMQuantType, native, ok bool) {
	switch t {
	case 0, 1, 30:
		return gprogram.QUANT_FP_32, false, true
	case 2:
		return gprogram.QUANT_Q_4_0, true, true
	case 8:
		return gprogram.QUANT_Q_8_0, true, true
	case 12:
		return gprogram.QUANT_Q_4_K, true, true
	case 13:
		return gprogram.QUANT_Q_5_K, true, true
	case 14:
		return gprogram.QUANT_Q_6_K, true, true
	}
	return 0, false, false
}

// ggmlTypeName names a ggml tensor type for error messages.
func ggmlTypeName(t uint32) string {
	names := map[uint32]string{0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
		10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16"}
	if n, ok := names[t]; ok {
		return n
	}
	return fmt.Sprintf("type %d", t)
}

// ggufWeights resolves the tensors of a GGUF checkpoint into the weight handles
// a compiled graph packs: block-quantised matrices as raw lazy uploads (no host
// copy, no dequantisation) and float tensors as lazily converted float32.
// Problems (missing tensors, wrong shapes, unsupported encodings) are collected
// and reported together by err, so a wrong checkpoint is diagnosed in one pass.
type ggufWeights struct {
	reader  *gguf.Reader
	loader  *core.ModelLoader
	missing []string
	errs    []error
}

func newGGUFWeights(base *core.BaseModelRunner, r *gguf.Reader) *ggufWeights {
	loader := core.NewModelLoaderWithProvider(base, ggufInfoProvider{r}, nil)
	loader.LazyUpload = true
	return &ggufWeights{reader: r, loader: loader}
}

// info returns the tensor, recording it as missing when absent.
func (w *ggufWeights) info(name string) (gguf.TensorInfo, bool) {
	t, ok := w.reader.Tensors()[name]
	if !ok {
		w.missing = append(w.missing, name)
	}
	return t, ok
}

func (w *ggufWeights) fail(format string, args ...any) {
	w.errs = append(w.errs, fmt.Errorf(format, args...))
}

// f32 returns the tensor name as a float32 weight of exactly n elements.
func (w *ggufWeights) f32(name string, n int) backend.DevicePtr {
	t, ok := w.info(name)
	if !ok {
		return nil
	}
	count := 1
	for _, d := range t.Dims {
		count *= intconv.To[int](d)
	}
	if count != n {
		w.fail("tensor %q has %d elements (dims %v), want %d", name, count, t.Dims, n)
		return nil
	}
	if _, native, ok := ggmlQuant(t.Type); !ok || native {
		w.fail("tensor %q is stored as %s, want a float tensor (F32/F16/BF16)", name, ggmlTypeName(t.Type))
		return nil
	}
	ptr := w.loader.GetGPUWeight(name)
	if ptr == nil {
		w.fail("tensor %q could not be resolved", name)
	}
	return ptr
}

// matrix returns the [out, in] matrix name in its native encoding.
func (w *ggufWeights) matrix(name string, in, out int) (graphs.QWeight, bool) {
	t, ok := w.info(name)
	if !ok {
		return graphs.QWeight{}, false
	}
	if len(t.Dims) != 2 || intconv.To[int](t.Dims[0]) != in || intconv.To[int](t.Dims[1]) != out {
		w.fail("tensor %q has dims %v, want [%d %d] (in, out)", name, t.Dims, in, out)
		return graphs.QWeight{}, false
	}
	q, native, ok := ggmlQuant(t.Type)
	if !ok {
		w.fail("tensor %q is stored as %s, which has no compiled GEMM kernel (supported: F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K)", name, ggmlTypeName(t.Type))
		return graphs.QWeight{}, false
	}
	if !native {
		p := w.f32(name, in*out)
		return graphs.QWeight{W: p, Quant: gprogram.QUANT_FP_32}, p != nil
	}
	rowBytes, err := graphs.QuantRowBytes(q, in)
	if err != nil {
		w.fail("tensor %q: %w", name, err)
		return graphs.QWeight{}, false
	}
	size := int64(out) * int64(rowBytes)
	if intconv.To[int64](t.SizeInBytes) != size || int64(len(t.Data)) < size {
		w.fail("tensor %q holds %d bytes (%d mapped), a %dx%d %s matrix needs %d", name, t.SizeInBytes, len(t.Data), out, in, ggmlTypeName(t.Type), size)
		return graphs.QWeight{}, false
	}
	return graphs.QWeight{W: core.NewLazyRawWeight(name, t.Data[:size]), Quant: q}, true
}

// linear returns prefix.weight as an [out, in] matrix and, when bias is set,
// prefix.bias as a float32 [out] vector.
func (w *ggufWeights) linear(prefix string, in, out int, bias bool) graphs.Linear {
	m, _ := w.matrix(prefix+".weight", in, out)
	l := graphs.Linear{W: m}
	if bias {
		l.B = w.f32(prefix+".bias", out)
	}
	return l
}

// err reports everything that went wrong, or nil.
func (w *ggufWeights) err(what string) error {
	var parts []string
	if len(w.missing) > 0 {
		sort.Strings(w.missing)
		parts = append(parts, "missing tensor(s) "+strings.Join(w.missing, ", "))
	}
	for _, e := range w.errs {
		parts = append(parts, e.Error())
	}
	if len(parts) == 0 {
		return nil
	}
	return fmt.Errorf("%s: %s", what, strings.Join(parts, "; "))
}
