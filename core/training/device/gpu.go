// Package gpu runs the trainer's heavy matrix products on a gpuer device
// (ROCm, CUDA, Metal) while the quantized base weights stay quantized in
// device memory.
//
// It plugs in at the ops.Weight seam: Provider wraps an arch.Weights so every
// projection that has a device kernel becomes a *Weight. A forward pass then
// uploads the activations, dequantizes the weight into a reusable scratch
// buffer on the device, multiplies, and reads the result back; backward does
// the same with W instead of W^T. Nothing else in the trainer changes, and the
// CPU reference stays the oracle the device path is tested against.
//
// This is the first GPU step, not the last: activations still cross the bus
// around every projection, and norms/attention/loss stay on the host. It
// removes the dominant cost (the projections are >95% of the FLOPs) and proves
// the seam; fusing the rest onto the device is follow-up work.
package device

import (
	"container/list"
	"fmt"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/weights"
)

// maxChunkElems (a var so tests can force the chunked path) bounds the dequantized scratch matrix (32M floats = 128 MB). A
// projection bigger than this (a 262k-row LM head) is processed in row chunks.
var maxChunkElems = 32 << 20

// Session owns the device, a stream and the scratch buffers every Weight shares.
type Session struct {
	G      *gpuer.Gpuer
	ctx    backend.DriverContext
	stream backend.Stream

	mu               sync.Mutex // one op on the device at a time: scratch is shared
	xbuf             scratch
	ybuf             scratch
	wbuf             scratch
	pl               pool // buffer pool behind Alloc and uploads
	prof             Profile
	stage            scratch             // host->device staging for streamed weights
	arena            stagingArena        // stream-ordered uploads on Metal (upload.go)
	abuf, bbuf, kbuf scratch             // bf16 operand copies and the split-K workspace of the gemm2 path
	wbf              scratch             // bf16 decode of a weight row chunk
	fs               map[string]*scratch // fused attention operand copies by name
	one              backend.DevicePtr   // the float 1 on the device
	flashState       int                 // 0 unknown, 1 on, 2 off
	flashBwd         bool                // the fused backward kernels are available
	loraState        int                 // 0 unknown, 1 on, 2 off
	deltaWide        int                 // 0 unknown, 1 on, 2 off (two-threads-per-column delta rule)
	hadWave          int                 // 0 unknown, 1 on, 2 off (wave-per-segment Hadamard)
	loraCalls        int                 // adapter products run through the folded path
	pinCount         int                 // successful PinBF16 calls (tests assert the pinned path was used)

	ballast       backend.DevicePtr // headroom held back while weights are being placed
	residentBytes int64
	streamedBytes int64
	streamedCount int
	forceStream   bool // tests: pretend the device is full
	weights       []backend.DevicePtr

	// expert stacks (experts.go)
	stackMu          sync.Mutex
	stackLRU         *list.List
	stackBytes       int64
	stackCap         int64
	stackUploads     int
	stackUploadBytes int64
	stacks           []*expertStack // registration order
	up               *uploader
	upInit           bool
	upGroup, upDir   int
	upSeen           bool

	// UploadWorkers is the number of pinned 32 MB staging slots / copy goroutines of the asynchronous expert upload (default 3 when <= 0).
	// Set it before the first expert stack is used.
	UploadWorkers int
}

type scratch struct {
	ptr backend.DevicePtr
	cap int64
}

// NewSession initialises a platform (gpuer.PLATFORM_AUTO picks the best one).
func NewSession(p gpuer.Platform) (*Session, error) {
	g, err := gpuer.New(p)
	if err != nil {
		return nil, err
	}
	st, err := g.Driver.CreateStream()
	if err != nil {
		_ = g.Close()
		return nil, err
	}
	return &Session{G: g, stream: st, ctx: backend.DriverContext{Driver: g.Driver, Stream: st}}, nil
}

// Name is the platform driver's name.
func (s *Session) Name() string { return s.G.Driver.Name() }

// Close frees every device buffer and the device.
func (s *Session) Close() error {
	s.closeUploader()
	for _, w := range s.weights {
		_ = s.G.Driver.Free(w)
	}
	for _, b := range []*scratch{&s.xbuf, &s.ybuf, &s.wbuf} {
		if b.ptr != nil {
			_ = s.G.Driver.Free(b.ptr)
		}
	}
	s.arena.free(s)
	_ = s.G.Driver.DestroyStream(s.stream)
	return s.G.Close()
}

func (s *Session) grow(b *scratch, bytes int64) error {
	if b.cap >= bytes {
		return nil
	}
	if b.ptr != nil {
		_ = s.G.Driver.Free(b.ptr)
		b.ptr = nil
	}
	p, err := s.G.Driver.Alloc(bytes)
	if err != nil {
		return fmt.Errorf("gpu: allocating %d MB scratch: %w", bytes>>20, err)
	}
	b.ptr, b.cap = p, bytes
	return nil
}

func f32bytes(f []float32) []byte {
	if len(f) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
}

func (s *Session) upload(b *scratch, f []float32) (backend.DevicePtr, error) {
	if err := s.grow(b, int64(len(f))*4); err != nil {
		return nil, err
	}
	return b.ptr, s.h2d(b.ptr, f32bytes(f))
}

func (s *Session) download(p backend.DevicePtr, f []float32) error {
	if err := s.syncDevice(); err != nil {
		return err
	}
	return s.G.Driver.MemcpyD2H(f32bytes(f), p)
}

// kind says how a device-resident tensor is decoded.
type kind int

const (
	kF32   kind = iota // plain float32, used as is
	kQuant             // decoded to bf16 by dequantize_to_bf16_kernel (quantised, F16 and BF16 storage)
)

// ggmlToBackend maps a ggml tensor type to gpuer's quant enum.
func ggmlToBackend(t uint32) (backend.QuantType, kind, bool) {
	switch t {
	case 0:
		return 0, kF32, true
	case 2:
		return backend.QUANT_Q_4_0, kQuant, true
	case 3:
		return backend.QUANT_Q_4_1, kQuant, true
	case 8:
		return backend.QUANT_Q_8_0, kQuant, true
	case 1:
		return backend.QUANT_FP_16, kQuant, true
	case 142:
		return backend.QUANT_PQ_2_0, kQuant, true
	case 30:
		return backend.QUANT_BF_16, kQuant, true
	case 12:
		return backend.QUANT_Q_4_K, kQuant, true
	case 13:
		return backend.QUANT_Q_5_K, kQuant, true
	case 14:
		return backend.QUANT_Q_6_K, kQuant, true
	}
	return 0, 0, false
}

// Weight is a projection resident on the device in its stored encoding.
type Weight struct {
	s        *Session
	out, in  int
	dev      backend.DevicePtr
	qt       backend.QuantType
	k        kind
	rowBytes int64
	bf16     backend.DevicePtr // whole-matrix bf16 copy while pinned (PinBF16)
	host     []byte            // set when the weight does not fit on the device: its rows are streamed per call
	// stack/stackOff: the weight is one expert of a stacked tensor; the stack is uploaded (and cached) as a whole, see experts.go
	stack    *expertStack
	stackOff int64
}

func (w *Weight) Out() int { return w.out }
func (w *Weight) In() int  { return w.in }

// chunkRows is how many output rows fit the scratch budget.
func (w *Weight) chunkRows() int {
	r := maxChunkElems / w.in
	if r < 1 {
		r = 1
	}
	if r > w.out {
		r = w.out
	}
	return r
}

// MulT computes y[m,out] = x[m,in] . W^T.
func (w *Weight) MulT(x []float32, m int, y []float32) {
	s := w.s
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := w.mulT(x, m, y); err != nil {
		panic(fmt.Sprintf("gpu: MulT %dx%d: %v", w.out, w.in, err))
	}
}

func (w *Weight) mulT(x []float32, m int, y []float32) error {
	s := w.s
	dx, err := s.upload(&s.xbuf, x[:m*w.in])
	if err != nil {
		return err
	}
	if err := s.grow(&s.ybuf, int64(m)*int64(w.out)*4); err != nil {
		return err
	}
	if w.bf16 != nil {
		err = w.mulTBF16(dx, s.ybuf.ptr, m)
	} else {
		err = w.mulTChunked(dx, s.ybuf.ptr, m)
	}
	if err != nil {
		return err
	}
	return s.download(s.ybuf.ptr, y[:m*w.out])
}

// MulBack computes dx[m,in] = dy[m,out] . W.
func (w *Weight) MulBack(dy []float32, m int, dx []float32) {
	s := w.s
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := w.mulBack(dy, m, dx); err != nil {
		panic(fmt.Sprintf("gpu: MulBack %dx%d: %v", w.out, w.in, err))
	}
}

func (w *Weight) mulBack(dy []float32, m int, dx []float32) error {
	s := w.s
	dd, err := s.upload(&s.xbuf, dy[:m*w.out])
	if err != nil {
		return err
	}
	if err := s.grow(&s.ybuf, int64(m)*int64(w.in)*4); err != nil {
		return err
	}
	if w.bf16 != nil {
		err = w.mulBackBF16(dd, s.ybuf.ptr, m)
	} else {
		err = w.mulBackChunked(dd, s.ybuf.ptr, m)
	}
	if err != nil {
		return err
	}
	return s.download(s.ybuf.ptr, dx[:m*w.in])
}

// upload places a weight on the device. ok=false means no device kernel can
// decode this storage type; the caller keeps the CPU weight.
func (s *Session) uploadWeight(raw []byte, ggmlType uint32, out, in int) (*Weight, bool, error) {
	qt, k, ok := ggmlToBackend(ggmlType)
	if !ok {
		return nil, false, nil
	}
	rowBytes := int64(len(raw) / out)
	var p backend.DevicePtr
	var err error
	if s.forceStream {
		err = fmt.Errorf("streaming forced")
	} else {
		p, err = s.G.Driver.Alloc(int64(len(raw)))
	}
	if err == nil {
		if err = s.h2d(p, raw); err != nil {
			_ = s.G.Driver.Free(p)
		}
	}
	if err != nil {
		// does not fit: keep the encoded rows on the host and stream them per call
		s.streamedBytes += int64(len(raw))
		s.streamedCount++
		return &Weight{s: s, out: out, in: in, qt: qt, k: k, rowBytes: rowBytes, host: raw}, true, nil
	}
	s.weights = append(s.weights, p)
	s.residentBytes += int64(len(raw))
	return &Weight{s: s, out: out, in: in, dev: p, qt: qt, k: k, rowBytes: rowBytes}, true, nil
}

// Provider wraps inner so its projections run on the device where possible.
// Embedding tables stay on the host (a gather is not worth a bus trip); a
// projection with an unsupported storage type silently stays on the CPU.
func (s *Session) Provider(inner arch.Weights) arch.Weights { return &provider{s: s, inner: inner} }

type provider struct {
	s     *Session
	inner arch.Weights
}

func (p *provider) Has(n string) bool { return p.inner.Has(n) }

func (p *provider) Rows(n string, rows, dim int) (ops.RowSource, error) {
	return p.inner.Rows(n, rows, dim)
}

func (p *provider) Vector(n string, c int, def float32) (*ops.Param, error) {
	return p.inner.Vector(n, c, def)
}

func (p *provider) Matrix(name string, out, in int) (ops.Weight, error) {
	w, err := p.inner.Matrix(name, out, in)
	if err != nil {
		return nil, err
	}
	switch q := w.(type) {
	case *weights.QWeight:
		raw, typ := q.Raw()
		if dw, ok, err := p.s.uploadWeight(raw, typ, out, in); err != nil {
			return nil, fmt.Errorf("gpu: uploading %s: %w", name, err)
		} else if ok {
			return dw, nil
		}
	case *ops.Dense:
		// dense float32 (from-scratch models, tests); trainable weights need dW, which
		// the device path does not produce, so only frozen ones move.
		if !q.P.Trainable {
			raw := f32bytes(q.P.W.Data)
			if dw, ok, err := p.s.uploadWeight(raw, 0, out, in); err != nil {
				return nil, err
			} else if ok {
				return dw, nil
			}
		}
	}
	return w, nil
}

// rawRows returns a device pointer to the stored (still encoded) bytes of rows
// [lo,hi): a view into the resident buffer, or, for a streamed weight, a staging
// buffer the rows were just copied into.
func (w *Weight) rawRows(lo, hi int) (backend.DevicePtr, error) {
	bytes := int64(hi-lo) * w.rowBytes
	if w.dev != nil {
		return w.dev.Offset(int64(lo)*w.rowBytes, bytes), nil
	}
	if w.stack != nil {
		base, err := w.stack.ensure()
		if err != nil {
			return nil, err
		}
		return base.Offset(w.stackOff+int64(lo)*w.rowBytes, bytes), nil
	}
	s := w.s
	if err := s.grow(&s.stage, bytes); err != nil {
		return nil, err
	}
	seg := w.host[int64(lo)*w.rowBytes : int64(lo)*w.rowBytes+bytes]
	if err := s.h2d(s.stage.ptr, seg); err != nil {
		return nil, err
	}
	return s.stage.ptr, nil
}

// Reserve holds back bytes of device memory while weights are placed, so the
// scratch buffers and activations a run needs later still fit. Call
// FinishLoading once the model is built. Without a reserve, the weights take
// everything the device has.
func (s *Session) Reserve(bytes int64) error {
	p, err := s.G.Driver.Alloc(bytes)
	if err != nil {
		return fmt.Errorf("gpu: reserving %d MB: %w", bytes>>20, err)
	}
	s.ballast = p
	return nil
}

// FinishLoading releases the reserve taken by Reserve.
func (s *Session) FinishLoading() {
	if s.ballast != nil {
		_ = s.G.Driver.Free(s.ballast)
		s.ballast = nil
	}
}

// Stats reports how the weights were placed.
func (s *Session) Stats() (residentMB, streamedMB int64, streamed int) {
	return s.residentBytes >> 20, s.streamedBytes >> 20, s.streamedCount
}
