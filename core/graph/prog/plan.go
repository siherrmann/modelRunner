package prog

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// Plan is a Builder that also owns the device memory its program needs: a lifetime-packed scratch arena for the
// intermediates (Scratch slots alias each other when their lifetimes are disjoint), program-owned input/output buffers
// (Input slots) and any extra device objects an op needs while it runs (PackedLayout, tables; registered with Own).
// Build compiles the recording and returns a Compiled that frees everything together.
//
// Typical use (encoder, vision tower, text encoder -- anything that runs the same shape over and over):
//
//	p := prog.NewPlan(eng, dctx)
//	in := p.Input(n * 4)                  // host fills it before every Run
//	h := p.Scratch(n * 4)                 // intermediate, packed into the arena
//	p.LayerNorm(w, b, in, h, rows, dim, eps)
//	c, err := p.Build()                   // allocate arena, capture, instantiate
//	c.Run()                               // one host call per replay
type Plan struct {
	*Builder
	own   []func()
	views *symViews
	// shared, when set, is the arena Build places the scratch in instead of allocating one (SetArena).
	shared *backend.Arena
	// stream is the stream NewPlan created because the context had none.
	stream backend.Stream
}

// NewPlan starts a recording for ops of eng on dctx's stream.
func NewPlan(eng backend.MathEngine, dctx backend.DriverContext) *Plan {
	var ownStream backend.Stream
	if dctx.Stream == nil && dctx.Driver != nil && eng != nil {
		// A graph can not be captured on the null stream: a model that runs on the default stream gets a stream of its own for
		// the program (ordered with the default stream by the driver, destroyed with the program).
		if st, err := dctx.Driver.CreateStream(); err == nil {
			dctx.Stream, ownStream = st, st
		}
	}
	b := &Builder{ctx: core.GPUContext{Driver: dctx.Driver, Stream: dctx.Stream}, eng: eng, ext: map[extKey]backend.Slot{}}
	if eng == nil || dctx.Driver == nil {
		b.err = fmt.Errorf("prog: NewPlan needs an engine and a driver")
		return &Plan{Builder: b}
	}
	b.rec = backend.NewRec(eng, dctx)
	return &Plan{Builder: b, stream: ownStream}
}

// Sym is a symbolic device pointer: memory that exists only inside a Plan (arena scratch or a program-owned input /
// output buffer). It implements backend.DevicePtr so model code written against device pointers (Offset slices of a
// per-head buffer, ...) records the same way for real weights and for plan memory; Builder.Slot maps it to its slot.
// Its address is meaningless outside the plan (Uintptr is 0): resolve it with Compiled.Ptr.
type Sym struct {
	root  backend.Slot
	off   int64
	size  int64
	whole int64 // size of the root slot
	views *symViews
}

type symViews struct {
	rec *backend.Rec
	m   map[[3]int64]backend.Slot
}

func (s *Sym) slot() backend.Slot {
	if s.off == 0 && s.size == s.whole {
		return s.root
	}
	k := [3]int64{int64(s.root), s.off, s.size}
	if v, ok := s.views.m[k]; ok {
		return v
	}
	v := s.views.rec.View(s.root, s.off, s.size)
	s.views.m[k] = v
	return v
}

// Uintptr is 0: the address is bound at Build.
func (s *Sym) Uintptr() uintptr { return 0 }

// RawPointer is 0: the address is bound at Build.
func (s *Sym) RawPointer() uintptr { return 0 }

// Size is the byte size of the (sub-)range.
func (s *Sym) Size() int64 { return s.size }

// Offset is a sub-range of the symbolic buffer.
func (s *Sym) Offset(offset, size int64) backend.DevicePtr {
	return &Sym{root: s.root, off: s.off + offset, size: size, whole: s.whole, views: s.views}
}

func (p *Plan) sym(root backend.Slot, bytes int64) *Sym {
	if p.views == nil {
		p.views = &symViews{rec: p.rec, m: map[[3]int64]backend.Slot{}}
	}
	return &Sym{root: root, size: bytes, whole: bytes, views: p.views}
}

// Scratch is an intermediate of `bytes` bytes (lifetime-packed into the arena, contents undefined before the first
// write). The result goes wherever the Builder takes a device pointer.
func (p *Plan) Scratch(bytes int64) backend.DevicePtr {
	if p.rec == nil {
		return nil
	}
	return p.sym(p.rec.Scratch(bytes), bytes)
}

// Input is program-owned memory that lives as long as the program: the host fills inputs before Run and reads
// outputs after it (Compiled.Ptr resolves it).
func (p *Plan) Input(bytes int64) backend.DevicePtr {
	if p.rec == nil {
		return nil
	}
	return p.sym(p.rec.Buf(bytes), bytes)
}

// Own registers a device buffer the program needs while it runs; it is freed with the program.
func (p *Plan) Own(d backend.DevicePtr) {
	if d != nil {
		drv := p.ctx.Driver
		p.own = append(p.own, func() { _ = drv.Free(d) })
	}
}

// OnRelease registers a cleanup (a PackedLayout.Free, a table) that runs when the program is released.
func (p *Plan) OnRelease(f func()) { p.own = append(p.own, f) }

// Compiled is a built program with the device memory it owns.
type Compiled struct {
	P *backend.Program
	// Aux is for the model: the slots of its inputs and outputs, shape facts.
	Aux   any
	arena *backend.Arena
	drv   backend.GPUDriver
	own   []func()
	ctx   backend.DriverContext
}

// Build allocates the arena, compiles the recording and returns the owning program.
func (p *Plan) Build() (*Compiled, error) {
	if err := p.Err(); err != nil {
		p.freeOwn()
		return nil, err
	}
	need, err := p.rec.ScratchBytes()
	if err != nil {
		p.freeOwn()
		return nil, err
	}
	dctx := p.ctx.DriverContext()
	var arena, owned *backend.Arena
	switch {
	case p.shared != nil:
		if need > p.shared.Size() {
			p.freeOwn()
			return nil, fmt.Errorf("prog: the program needs %d scratch bytes, the shared arena holds %d", need, p.shared.Size())
		}
		arena = p.shared
	case need > 0:
		if owned, err = backend.NewArena(dctx.Driver, need); err != nil {
			p.freeOwn()
			return nil, err
		}
		arena = owned
	}
	prog, err := p.rec.Build(arena)
	if err != nil {
		owned.Free()
		p.freeOwn()
		return nil, err
	}
	c := &Compiled{P: prog, arena: owned, drv: dctx.Driver, own: p.own, ctx: dctx}
	if p.stream != nil {
		c.own = append(c.own, func() { _ = dctx.Driver.DestroyStream(p.stream) })
	}
	return c, nil
}

func (p *Plan) freeOwn() {
	if p.stream != nil {
		_ = p.ctx.Driver.DestroyStream(p.stream)
		p.stream = nil
	}
	for _, f := range p.own {
		f()
	}
	p.own = nil
}

// Ptr resolves a symbolic buffer (Plan.Input, Plan.Scratch) to its device pointer.
func (c *Compiled) Ptr(d backend.DevicePtr) backend.DevicePtr {
	s, ok := d.(*Sym)
	if !ok {
		return d
	}
	return c.P.Ptr(s.slot())
}

// Ops is the number of recorded ops.
func (c *Compiled) Ops() int { return c.P.Ops() }

// Run replays the program and hands the stream to the driver (results are readable with MemcpyD2H / MemcpyD2D, which
// drain the device).
func (c *Compiled) Run() error {
	if err := c.P.Launch(); err != nil {
		return err
	}
	return c.drv.CommitDeferred(c.ctx.Stream)
}

// Release frees the compiled graph, the arena and the owned buffers.
func (c *Compiled) Release() {
	if c == nil {
		return
	}
	c.P.Release()
	c.arena.Free()
	for _, f := range c.own {
		f()
	}
	c.own = nil
}

// Cache holds compiled programs by shape key with a bound: when more than Limit programs are held the oldest is
// released. All methods are safe for concurrent use; a model that shares the cache between goroutines must serialise
// Run on the programs it gets (they share the stream and the program's own buffers).
type Cache[K comparable] struct {
	mu    sync.Mutex
	limit int
	order []K
	m     map[K]*Compiled
	// Builds counts compilations (tests, profiling).
	Builds int
}

// NewCache returns a cache holding at most limit programs (limit <= 0: unbounded).
func NewCache[K comparable](limit int) *Cache[K] {
	return &Cache[K]{limit: limit, m: map[K]*Compiled{}}
}

// GetOr returns the program of shape k, compiling it with build on first use.
func (c *Cache[K]) GetOr(k K, build func() (*Compiled, error)) (*Compiled, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if p, ok := c.m[k]; ok {
		return p, nil
	}
	p, err := build()
	if err != nil {
		return nil, err
	}
	c.Builds++
	if c.limit > 0 && len(c.order) >= c.limit {
		old := c.order[0]
		c.order = c.order[1:]
		c.m[old].Release()
		delete(c.m, old)
	}
	c.m[k] = p
	c.order = append(c.order, k)
	return p, nil
}

// Len is the number of cached programs.
func (c *Cache[K]) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.m)
}

// Release frees every cached program.
func (c *Cache[K]) Release() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, p := range c.m {
		p.Release()
		delete(c.m, k)
	}
	c.order = nil
}

// RunOnce compiles the recording, replays it once, waits for it and frees everything: set-up work that runs a single
// time (a norm over a constant table at load) and still goes through the one compiled path.
func (p *Plan) RunOnce() error {
	c, err := p.Build()
	if err != nil {
		return err
	}
	defer c.Release()
	if err := c.Run(); err != nil {
		return err
	}
	return c.drv.SynchronizeDevice()
}

// Int32Bytes is the little-endian byte image of s (token ids, positions, boundaries uploaded to program inputs).
func Int32Bytes(s []int32) []byte {
	b := make([]byte, len(s)*4)
	for i, x := range s {
		u := intconv.Wrap[uint32](x)
		b[i*4], b[i*4+1], b[i*4+2], b[i*4+3] = intconv.Wrap[byte](u), intconv.Wrap[byte](u>>8), intconv.Wrap[byte](u>>16), byte(u>>24)
	}
	return b
}

// Fail makes Build fail with err: a model helper that hits an error while recording (a weight that could not be prepared)
// reports it here instead of recording a half program.
func (p *Plan) Fail(err error) {
	if p.Builder.err == nil {
		p.Builder.err = err
	}
}

// ScratchBytes is the arena size the recording needs (the lifetime-packed scratch).
func (p *Plan) ScratchBytes() (int64, error) {
	if err := p.Err(); err != nil {
		return 0, err
	}
	return p.rec.ScratchBytes()
}

// SetArena makes Build place the scratch in a (owned and freed by the caller, at least ScratchBytes large) instead of allocating
// an arena of its own: programs that replay one after another on the same stream never use their scratch at the same time, so one
// arena of the largest program's size serves them all. The caller frees the arena only after every program built on it is released.
func (p *Plan) SetArena(a *backend.Arena) { p.shared = a }
