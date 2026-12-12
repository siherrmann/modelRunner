// Package graph is the static computation graph the trainer executes: named
// values, nodes that each wrap one ops.Op, and an executor that runs the
// forward pass, keeps what backward needs, and walks the nodes in reverse.
//
// It is the training-side counterpart of gpuer's program builder: an
// architecture is described once as data (see package arch), not coded as
// control flow, so a new model family is a new builder, not a new trainer.
//
// Three things the executor does that a naive reverse walk would not:
//
//   - Target pruning. Forward(targets...) only runs the nodes the requested
//     values depend on, so generation never pays for the loss head and
//     training never pays for the logits head.
//   - Frozen-prefix skipping. A value needs a gradient only if something
//     trainable lies upstream of it. With LoRA on the last 8 layers, the first
//     layers run forward only and their backward is skipped outright.
//   - Block checkpointing. Nodes grouped into a block (one transformer layer)
//     drop their intermediate activations after the forward pass and rebuild
//     them when backward reaches the block, trading one extra forward pass for
//     activation memory that scales with layers x hidden, not layers x everything.
package autograd

import (
	"fmt"
	"time"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
)

// Node is one op applied to named input values, producing one named value.
type Node struct {
	Name  string
	Op    ops.Op
	In    []string
	Out   string
	Block int // checkpoint group, -1 for none

	in  []int // value ids
	out int
}

// Graph is an immutable, built graph.
type Graph struct {
	Nodes  []*Node
	Inputs []string

	valIndex map[string]int
	valName  []string
	producer []int   // value id -> node index, -1 for graph inputs
	consumer [][]int // value id -> node indices that read it
	blocks   []blockSpan
}

type blockSpan struct{ first, last int } // node indices, inclusive

// Builder assembles a Graph.
type Builder struct {
	inputs []string
	nodes  []*Node
	seen   map[string]bool
	block  int
	nblock int
}

// NewBuilder starts a graph whose external inputs are the given value names.
func NewBuilder(inputs ...string) *Builder {
	b := &Builder{inputs: inputs, seen: map[string]bool{}, block: -1}
	for _, in := range inputs {
		b.seen[in] = true
	}
	return b
}

// BeginBlock starts a checkpoint group; every node added until EndBlock belongs to it.
func (b *Builder) BeginBlock() {
	b.block = b.nblock
	b.nblock++
}

// EndBlock closes the current group.
func (b *Builder) EndBlock() { b.block = -1 }

// Add appends a node computing out = op(in...) and returns out so calls chain.
func (b *Builder) Add(op ops.Op, out string, in ...string) string {
	for _, v := range in {
		if !b.seen[v] {
			panic(fmt.Sprintf("graph: node %q reads undefined value %q", out, v))
		}
	}
	if b.seen[out] {
		panic(fmt.Sprintf("graph: value %q defined twice", out))
	}
	b.seen[out] = true
	b.nodes = append(b.nodes, &Node{Name: out, Op: op, In: in, Out: out, Block: b.block})
	return out
}

// Build validates and indexes the graph.
func (b *Builder) Build() *Graph {
	g := &Graph{Nodes: b.nodes, Inputs: b.inputs, valIndex: map[string]int{}}
	add := func(name string) int {
		id := len(g.valName)
		g.valIndex[name] = id
		g.valName = append(g.valName, name)
		g.producer = append(g.producer, -1)
		g.consumer = append(g.consumer, nil)
		return id
	}
	for _, in := range g.Inputs {
		add(in)
	}
	for ni, n := range g.Nodes {
		n.out = add(n.Out)
		g.producer[n.out] = ni
		n.in = make([]int, len(n.In))
		for i, v := range n.In {
			n.in[i] = g.valIndex[v]
			g.consumer[n.in[i]] = append(g.consumer[n.in[i]], ni)
		}
	}
	g.blocks = make([]blockSpan, b.nblock)
	for i := range g.blocks {
		g.blocks[i] = blockSpan{first: -1, last: -1}
	}
	for ni, n := range g.Nodes {
		if n.Block < 0 {
			continue
		}
		s := &g.blocks[n.Block]
		if s.first < 0 {
			s.first = ni
		} else if s.last != ni-1 {
			panic(fmt.Sprintf("graph: block %d is not contiguous at node %q", n.Block, n.Name))
		}
		s.last = ni
	}
	return g
}

// Params returns every distinct parameter in node order.
func (g *Graph) Params() []*ops.Param {
	var ps []*ops.Param
	seen := map[*ops.Param]bool{}
	for _, n := range g.Nodes {
		for _, p := range n.Op.Params() {
			if !seen[p] {
				seen[p] = true
				ps = append(ps, p)
			}
		}
	}
	return ps
}

// Trainable returns the parameters currently marked trainable.
func (g *Graph) Trainable() []*ops.Param {
	var ps []*ops.Param
	for _, p := range g.Params() {
		if p.Trainable {
			ps = append(ps, p)
		}
	}
	return ps
}

// ZeroGrad clears all accumulated gradients.
func (g *Graph) ZeroGrad() {
	for _, p := range g.Params() {
		p.ZeroGrad()
	}
}

// Options controls one forward pass.
type Options struct {
	// Checkpoint drops block-internal activations after forward and rebuilds
	// them during backward.
	Checkpoint bool
	// Device, when set, runs every op that implements ops.DevOp on the device;
	// the rest fall back to their host implementation with an automatic
	// download/upload. Call Run.Close when done so device buffers are returned.
	Device ops.Dev
	// Frozen, when set, caches what the frozen part of the graph computes per input (see FrozenCache).
	Frozen *FrozenCache
	// Prof, when set, times every node (the per-op-kind table of bench adapter --prof).
	Prof *Prof
}

// Run is the state of one forward pass, consumed by Backward.
type Run struct {
	g        *Graph
	opt      Options
	dev      ops.Dev
	vals     []*tensor.T
	saved    []any // by node
	ran      []bool
	needGrad []bool
	dropped  []bool // by block: activations currently discarded
	targets  map[int]bool
	refs     map[*tensor.T]int // live gradient holders (device mode only)

	// frozen-prefix cache state (see frozen.go): boundary lists the values the frozen part hands on;
	// pinned values are never dropped by checkpointing, borrowed ones belong to the cache.
	boundary []int
	pinned   []bool
	borrowed []bool
	fill     bool
	phase    string // "fwd" or "restore" while execNode runs (Prof)
}

// Forward runs the nodes the requested values depend on.
func (g *Graph) Forward(inputs map[string]*tensor.T, targets []string, opt Options) (*Run, error) {
	r := &Run{
		g: g, opt: opt,
		vals:     make([]*tensor.T, len(g.valName)),
		saved:    make([]any, len(g.Nodes)),
		ran:      make([]bool, len(g.Nodes)),
		needGrad: make([]bool, len(g.valName)),
		dropped:  make([]bool, len(g.blocks)),
		targets:  map[int]bool{},
		dev:      opt.Device,
		refs:     map[*tensor.T]int{},
		pinned:   make([]bool, len(g.valName)),
		borrowed: make([]bool, len(g.valName)),
	}
	for _, name := range g.Inputs {
		t, ok := inputs[name]
		if !ok {
			return nil, fmt.Errorf("graph: missing input %q", name)
		}
		r.vals[g.valIndex[name]] = t
	}
	// prune: walk back from the targets
	need := make([]bool, len(g.Nodes))
	var mark func(v int)
	mark = func(v int) {
		ni := g.producer[v]
		if ni < 0 || need[ni] {
			return
		}
		need[ni] = true
		for _, in := range g.Nodes[ni].in {
			mark(in)
		}
	}
	for _, name := range targets {
		id, ok := g.valIndex[name]
		if !ok {
			return nil, fmt.Errorf("graph: unknown target %q", name)
		}
		r.targets[id] = true
		mark(id)
	}
	// gradient propagation flags: a value needs a gradient when something trainable lies upstream
	for ni, n := range g.Nodes {
		if !need[ni] {
			continue
		}
		ng := false
		for _, p := range n.Op.Params() {
			if p.Trainable {
				ng = true
			}
		}
		for _, in := range n.in {
			if r.needGrad[in] {
				ng = true
			}
		}
		r.needGrad[n.out] = ng
	}
	var frozen []bool
	var key uint64
	if opt.Frozen != nil {
		frozen = g.frozenSet(need, r.needGrad)
		r.boundary = g.boundary(frozen, r.targets)
		key = g.inputKey(inputs)
		for _, id := range r.boundary {
			r.pinned[id] = true // never dropped by checkpointing: the cache or a later node needs it
		}
		if e := opt.Frozen.get(key, frozen); e != nil {
			for id, t := range e.vals {
				r.vals[id] = t
				r.borrowed[id] = true
			}
		} else if he := opt.Frozen.getHost(key, frozen); he != nil {
			for id, hv := range he.vals {
				t := tensor.FromData(hv.data, hv.shape...)
				t.Transient = r.dev != nil // the run frees the device copy it makes of the shared host data
				r.vals[id] = t
			}
		} else {
			r.fill = true
		}
	}
	for ni, n := range g.Nodes {
		if !need[ni] || (frozen != nil && frozen[ni] && !r.fill) {
			continue
		}
		r.phase = "fwd"
		r.execNode(ni)
		r.ran[ni] = true
		if opt.Checkpoint && n.Block >= 0 && g.blocks[n.Block].last == ni {
			r.dropBlock(n.Block)
		}
	}
	if r.fill {
		r.handOver(key, frozen)
	}
	return r, nil
}

// handOver ends a pass that ran the frozen nodes: their boundary values go to the cache (or stay
// with the run when the cache is over budget) and everything else they produced is released, because
// no backward pass ever visits them.
func (r *Run) handOver(key uint64, frozen []bool) {
	boundary := map[int]*tensor.T{}
	for _, id := range r.boundary {
		boundary[id] = r.vals[id]
	}
	r.opt.Frozen.putHost(key, frozen, boundary)
	for ni := range r.g.Nodes {
		if !frozen[ni] {
			continue
		}
		r.freeSaved(ni)
		if id := r.g.Nodes[ni].out; boundary[id] == nil && r.vals[id] != nil {
			if r.dev != nil {
				r.vals[id].Free()
			}
			r.vals[id] = nil
		}
		r.ran[ni] = false
	}
	if r.opt.Frozen.put(key, frozen, boundary) {
		for id := range boundary {
			r.borrowed[id] = true
		}
	}
}

func (r *Run) execNode(ni int) {
	n := r.g.Nodes[ni]
	if p := r.opt.Prof; p != nil {
		t0 := p.begin()
		defer p.end(r.phase, t0, n.Op.Kind(), n.Name)
	}
	in := make([]*tensor.T, len(n.in))
	for i, id := range n.in {
		in[i] = r.vals[id]
		if in[i] == nil {
			panic(fmt.Sprintf("graph: node %q input %q has no value (activation dropped?)", n.Name, n.In[i]))
		}
	}
	if r.dev != nil {
		if dop, ok := ops.AsDevOp(n.Op); ok {
			out, saved := dop.ForwardDev(r.dev, in)
			r.vals[n.out], r.saved[ni] = out, saved
			return
		}
	}
	for _, t := range in {
		t.Host() // a host op reads Data directly
	}
	out, saved := n.Op.Forward(in)
	if r.dev != nil {
		out.Transient = true // any device copy a later op makes of it is ours to free
	}
	r.vals[n.out] = out
	r.saved[ni] = saved
}

// freeSaved returns the device tensors a node's saved state owns.
func (r *Run) freeSaved(ni int) {
	if rel, ok := r.saved[ni].(ops.Releaser); ok {
		rel.Release()
	}
	r.saved[ni] = nil
}

// escapes reports whether node ni's output is read outside its block or is a target.
func (r *Run) escapes(ni int) bool {
	n := r.g.Nodes[ni]
	if r.targets[n.out] {
		return true
	}
	for _, c := range r.g.consumer[n.out] {
		if r.g.Nodes[c].Block != n.Block {
			return true
		}
	}
	return false
}

func (r *Run) dropBlock(b int) {
	s := r.g.blocks[b]
	for ni := s.first; ni <= s.last; ni++ {
		r.freeSaved(ni)
		if !r.escapes(ni) && !r.pinned[r.g.Nodes[ni].out] {
			id := r.g.Nodes[ni].out
			if r.dev != nil && r.vals[id] != nil {
				r.vals[id].Free()
			}
			r.vals[id] = nil
		}
	}
	r.dropped[b] = true
}

func (r *Run) restoreBlock(b int) {
	s := r.g.blocks[b]
	for ni := s.first; ni <= s.last; ni++ {
		if !r.ran[ni] {
			continue
		}
		id := r.g.Nodes[ni].out
		old := r.vals[id] // still alive when the value escapes the block
		r.phase = "restore"
		r.execNode(ni)
		if old != nil {
			// keep the original tensor (callers and later nodes hold it); the
			// recomputed one only existed to rebuild the saved state
			if r.vals[id] != old && r.dev != nil {
				r.vals[id].Free()
			}
			r.vals[id] = old
		}
	}
	r.dropped[b] = false
}

// Value returns a computed value by name (nil if it was pruned or dropped).
func (r *Run) Value(name string) *tensor.T {
	id, ok := r.g.valIndex[name]
	if !ok {
		return nil
	}
	return r.vals[id]
}

// Backward propagates seeds (gradients of target values, e.g. 1/tokens for the
// hold / release0 / drop implement reference counting for gradient tensors in
// device mode (ops such as Add hand the same tensor to several inputs).
func (r *Run) hold(t *tensor.T) {
	if r.dev != nil {
		r.refs[t]++
	}
}

// drop gives up one reference and frees the tensor when it was the last.
func (r *Run) drop(t *tensor.T) {
	if r.dev == nil || t == nil {
		return
	}
	if r.refs[t]--; r.refs[t] <= 0 {
		delete(r.refs, t)
		t.Free()
	}
}

// release0 frees a freshly produced tensor nobody holds.
func (r *Run) release0(t *tensor.T) {
	if r.dev != nil && t != nil && r.refs[t] == 0 {
		t.Free()
	}
}

// Backward propagates seeds (gradients of target values, e.g. 1/tokens for the
// loss) back through the graph, accumulating into the trainable Params.
func (r *Run) Backward(seeds map[string]*tensor.T) error {
	g := r.g
	grads := make([]*tensor.T, len(g.valName))
	for name, s := range seeds {
		id, ok := g.valIndex[name]
		if !ok {
			return fmt.Errorf("graph: unknown seed %q", name)
		}
		grads[id] = s
		r.hold(s)
	}
	add := func(a, b *tensor.T) *tensor.T {
		if r.dev != nil {
			return r.dev.Add(a, b)
		}
		s := a.Clone()
		s.AddInPlace(b)
		return s
	}
	accumulate := func(id int, d *tensor.T) {
		cur := grads[id]
		if cur == nil {
			grads[id] = d
			r.hold(d)
			return
		}
		sum := add(cur, d)
		r.hold(sum)
		r.drop(cur)
		grads[id] = sum
		r.release0(d)
	}
	for ni := len(g.Nodes) - 1; ni >= 0; ni-- {
		n := g.Nodes[ni]
		if !r.ran[ni] || grads[n.out] == nil || !r.needGrad[n.out] {
			continue
		}
		if n.Block >= 0 && r.dropped[n.Block] {
			r.restoreBlock(n.Block)
		}
		in := make([]*tensor.T, len(n.in))
		need := make([]bool, len(n.in))
		for i, id := range n.in {
			in[i] = r.vals[id]
			need[i] = r.needGrad[id]
		}
		bc := &ops.BackCtx{In: in, Out: r.vals[n.out], Saved: r.saved[ni], NeedIn: need}
		var bt0 time.Time
		if r.opt.Prof != nil {
			bt0 = r.opt.Prof.begin()
		}
		dOut := grads[n.out]
		var dIn []*tensor.T
		if dop, ok := ops.AsDevOp(n.Op); ok && r.dev != nil {
			dIn = dop.BackwardDev(r.dev, bc, dOut)
		} else {
			for _, t := range in {
				t.Host()
			}
			bc.Out.Host()
			dOut.Host()
			dIn = n.Op.Backward(bc, dOut)
			if r.dev != nil {
				for _, d := range dIn {
					if d != nil {
						d.Transient = true
					}
				}
			}
		}
		if r.opt.Prof != nil {
			r.opt.Prof.end("bwd", bt0, n.Op.Kind(), n.Name)
		}
		for i, id := range n.in {
			if i >= len(dIn) || dIn[i] == nil {
				continue
			}
			if need[i] {
				accumulate(id, dIn[i])
			} else {
				r.release0(dIn[i])
			}
		}
		grads[n.out] = nil
		r.drop(dOut)
		r.freeSaved(ni)
		if r.opt.Checkpoint && n.Block >= 0 && g.blocks[n.Block].first == ni {
			r.dropBlock(n.Block)
		}
	}
	for _, t := range grads {
		r.drop(t) // gradients that reached a graph input
	}
	return nil
}

// Close returns every device buffer the run still holds. It is safe to call
// more than once, and a no-op for a host run.
func (r *Run) Close() {
	if r.dev == nil {
		return
	}
	for ni := range r.saved {
		r.freeSaved(ni)
	}
	for i, v := range r.vals {
		if v != nil {
			if !r.borrowed[i] {
				v.Free()
			}
			r.vals[i] = nil
		}
	}
	for t := range r.refs {
		t.Free()
		delete(r.refs, t)
	}
}
