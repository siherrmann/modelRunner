package device

import (
	"container/list"
	"fmt"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/siherrmann/modelrunner/core/training/weights"
)

// Mixture-of-experts weights on the device. A model like Recursive Flint has 47 layers x 3 stacked expert tensors of 168 MB (Q4_1): 22 GB
// that cannot live on a 16 GB device next to the activations. The unit of residency is one STACK (all 256 experts of one projection of
// one layer): a training pass over a layer touches every expert (T x top-k assignments over 256 experts), so the whole stack is uploaded in
// one large copy when a layer is entered and the expert matrices are served as views into it. A small LRU of stacks stays resident, so the
// recompute-forward and the backward of a checkpointed block (which run back to back) share one upload.

// stackBudget is the device memory the resident stacks may take: 1536 MB, three layers of a Recursive Flint sized model.
func stackBudget() int64 {
	return 1536 << 20
}

type expertStack struct {
	s    *Session
	raw  []byte
	dev  backend.DevicePtr
	elem *list.Element

	// asynchronous upload (expert_upload.go)
	seq, group int // registration order; stacks are registered per layer (gate, up, down), group = layer
	pending    bool
	ready      chan struct{}
	ev         uintptr
	err        error
}

func (st *expertStack) ensure() (backend.DevicePtr, error) {
	s := st.s
	s.stackMu.Lock()
	defer s.stackMu.Unlock()
	if u := s.initUploader(); u != nil {
		return st.ensureAsync(u)
	}
	if st.dev != nil {
		s.stackLRU.MoveToFront(st.elem)
		return st.dev, nil
	}
	need := int64(len(st.raw))
	// kernels already queued may still read a stack that is about to be evicted
	for s.stackBytes+need > s.stackCap && s.stackLRU.Len() > 0 {
		last := s.stackLRU.Back()
		old := last.Value.(*expertStack)
		if err := s.Sync(); err != nil {
			return nil, err
		}
		_ = s.G.Driver.Free(old.dev)
		s.stackBytes -= int64(len(old.raw))
		old.dev, old.elem = nil, nil
		s.stackLRU.Remove(last)
	}
	p, err := s.G.Driver.Alloc(need)
	if err != nil {
		return nil, fmt.Errorf("gpu: expert stack of %d MB: %w", need>>20, err)
	}
	if err := s.Sync(); err != nil { // the copy is not ordered with the compute stream
		return nil, err
	}
	if err := s.h2d(p, st.raw); err != nil {
		_ = s.G.Driver.Free(p)
		return nil, err
	}
	st.dev, st.elem = p, s.stackLRU.PushFront(st)
	s.stackBytes += need
	s.stackUploads++
	s.stackUploadBytes += need
	return p, nil
}

// Experts implements arch.ExpertWeights on top of the inner provider's stacked tensors.
func (p *provider) Experts(name string, n, out, in int) ([]ops.Weight, error) {
	ep, ok := p.inner.(interface {
		ExpertStack(name string, n, out, in int) (*weights.ExpertStack, error)
	})
	if !ok {
		if ew, ok := p.inner.(arch.ExpertWeights); ok {
			return ew.Experts(name, n, out, in) // host-side experts (tests)
		}
		return nil, fmt.Errorf("gpu: provider %T has no stacked expert tensors", p.inner)
	}
	st, err := ep.ExpertStack(name, n, out, in)
	if err != nil {
		return nil, err
	}
	qt, k, ok := ggmlToBackend(st.Type)
	if !ok {
		return nil, fmt.Errorf("gpu: expert tensor %s has storage type %d the device cannot decode", name, st.Type)
	}
	s := p.s
	if s.stackCap == 0 {
		s.stackCap = stackBudget()
		s.stackLRU = list.New()
	}
	stack := &expertStack{s: s, raw: st.Raw, seq: len(s.stacks)}
	stack.group = stack.seq / 3
	s.stacks = append(s.stacks, stack)
	rowBytes := int64(st.BytesPerExp / out)
	ws := make([]ops.Weight, n)
	for e := range ws {
		ws[e] = &Weight{s: s, out: out, in: in, qt: qt, k: k, rowBytes: rowBytes, stack: stack, stackOff: int64(e) * int64(st.BytesPerExp)}
	}
	s.streamedBytes += int64(len(st.Raw))
	s.streamedCount += n
	return ws, nil
}

// StackUploads is how many expert stacks were copied to the device so far (a measure of the streaming traffic).
func (s *Session) StackUploads() int { return s.stackUploads }

// UploadDense places a frozen dense float32 matrix on the device (tests and small auxiliary weights).
func (s *Session) UploadDense(d *ops.Dense) (ops.Weight, error) {
	w, ok, err := s.uploadWeight(f32bytes(d.P.W.Data), 0, d.Out(), d.In())
	if err != nil || !ok {
		return d, err
	}
	return w, nil
}

// StackBytes is how many bytes of expert stacks were copied to the device so far.
func (s *Session) StackBytes() int64 { return s.stackUploadBytes }

// IsExpertStack reports that w is one expert of a stacked tensor.
func (w *Weight) IsExpertStack() bool { return w.stack != nil }

// ExpertMatBytes is the encoded size of one expert matrix of the stack.
func (w *Weight) ExpertMatBytes() int64 { return w.rowBytes * int64(w.out) }

var _ ops.MoEDev = (*Session)(nil)

// LaunchMoE is Launch with one more argument kind: a stacked expert weight stands for the device address of its whole stack (uploaded if it is
// not resident). Stacks named in one call stay resident for it (the LRU holds at least the three stacks of a layer).
func (s *Session) LaunchMoE(kernel string, grid, block [3]int, args ...any) error {
	var bufs []backend.DevicePtr
	var scalars []any
	for _, a := range args {
		switch v := a.(type) {
		case *tensor.T:
			p, err := s.ptr(v)
			if err != nil {
				return err
			}
			bufs = append(bufs, p)
		case *Weight:
			if v.stack == nil {
				return fmt.Errorf("gpu: %s: weight is not an expert stack", kernel)
			}
			p, err := v.stack.ensure()
			if err != nil {
				return err
			}
			bufs = append(bufs, p)
		case int:
			scalars = append(scalars, intconv.To[int32](v))
		case int32, uint32, float32, uint64:
			scalars = append(scalars, v)
		default:
			return fmt.Errorf("gpu: unsupported kernel argument %T for %s", a, kernel)
		}
	}
	t0 := time.Now()
	defer func() { s.prof.Launches++; s.prof.LaunchTime += time.Since(t0) }()
	g := [3]uint32{intconv.To[uint32](grid[0]), intconv.To[uint32](grid[1]), intconv.To[uint32](grid[2])}
	b := [3]uint32{intconv.To[uint32](block[0]), intconv.To[uint32](block[1]), intconv.To[uint32](block[2])}
	return s.G.Engine.DispatchKernel(s.ctx, kernel, g, b, bufs, scalars)
}

// UploadQuantized places a frozen matrix stored as ggml type ggmlType (raw encoded rows) on the device (tests, benchmarks).
func (s *Session) UploadQuantized(raw []byte, ggmlType uint32, out, in int) (ops.Weight, error) {
	w, ok, err := s.uploadWeight(raw, ggmlType, out, in)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("gpu: ggml type %d has no device decoder", ggmlType)
	}
	return w, nil
}
