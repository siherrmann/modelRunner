package llm

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/membytes"
)

// expertsCold.go: the third place for routed experts, for models whose experts fit neither into VRAM nor into the host memory the GPU can read. Such
// a cold expert stays in the checkpoint file, which the page cache of the system keeps in ordinary memory. The compiled programs are cut behind every
// router (splitRoutes). There the host reads which experts were chosen and brings the cold ones among them to a stage in GPU-readable memory
// (expertStore.fetch) before the next piece runs. A model whose experts all have a place has programs of one piece and never waits.

// coldExpert is the place of an expert that has none in VRAM or in host memory.
const coldExpert = -1

// expertStage is GPU-readable memory that the cold experts of all layers share. It is written in turns, so an expert stays until its memory is needed again.
type expertStage struct {
	unit  int64
	host  *hostBlock
	owner []int32 // per slot: layer*experts+expert, -1 = free
	round []int32 // per slot: the last fetch that needed it
	turn  int32   // fetches so far
	next  int
	slot  map[int32]int // of the experts that are here
}

// newExpertStage allocates a stage for slots experts of up to unit bytes.
func newExpertStage(driver backend.GPUDriver, unit int64, slots int) (*expertStage, error) {
	host, err := newHostBlock(driver, int64(slots)*unit)
	if err != nil {
		return nil, fmt.Errorf("expert stage of %d MB: %w", int64(slots)*unit>>20, err)
	}
	g := &expertStage{unit: unit, host: host, owner: make([]int32, slots), round: make([]int32, slots), slot: map[int32]int{}}
	for i := range g.owner {
		g.owner[i] = -1
	}
	return g, nil
}

// bytes is the memory of a slot.
func (g *expertStage) bytes(slot int) []byte { return g.host.bytes[int64(slot)*g.unit:][:g.unit] }

// address is where the GPU finds a slot.
func (g *expertStage) address(slot int) uint64 {
	return expertAddress(g.host.device) + intconv.To[uint64](slot)*intconv.To[uint64](g.unit)
}

// drop frees the slot of an expert, if it has one.
func (g *expertStage) drop(id int32) {
	if slot, ok := g.slot[id]; ok {
		g.owner[slot] = -1
		delete(g.slot, id)
	}
}

// claim gives every expert of ids a slot that the others keep. missing are those whose bytes are not there yet, evicted the experts that had to go.
func (g *expertStage) claim(ids []int32) (missing, evicted []int32, err error) {
	if len(ids) > len(g.owner) {
		return nil, nil, fmt.Errorf("%d cold experts at once, the stage has room for %d", len(ids), len(g.owner))
	}
	g.turn++
	for _, id := range ids {
		if slot, ok := g.slot[id]; ok {
			g.round[slot] = g.turn
		} else {
			missing = append(missing, id)
		}
	}
	for _, id := range missing {
		for g.round[g.next] == g.turn {
			g.next = (g.next + 1) % len(g.owner)
		}
		if old := g.owner[g.next]; old >= 0 {
			evicted = append(evicted, old)
			g.drop(old)
		}
		g.owner[g.next], g.round[g.next], g.slot[id] = id, g.turn, g.next
	}
	return missing, evicted, nil
}

// close frees the stage. Idempotent.
func (g *expertStage) close() {
	if g != nil {
		g.host.close()
	}
}

// readExpert writes the unit of an expert to dst, in the formats of the layer.
func (s *expertStore) readExpert(worker, l, e int, dst []byte) error {
	for i, p := range s.stored[l].parts {
		to := s.geometry[l].typeOf(p.first)
		at, size := s.geometry[l].matrices(p.first, p.count)
		stored := dst[at:][:size]
		if p.typ != to {
			stored = make([]byte, p.size)
		}
		if err := s.source.load(worker, l, i, e, stored); err != nil {
			return fmt.Errorf("expert %d: %w", e, err)
		}
		if p.typ != to {
			if err := convertWeights(p.typ, stored, to, dst[at:][:size], s.stored[l].values(p)); err != nil {
				return fmt.Errorf("expert %d: %w", e, err)
			}
		}
	}
	return nil
}

// readExperts reads n experts at the same time; expert names the i-th one and its destination.
func (s *expertStore) readExperts(n int, expert func(i int) (layer, e int, dst []byte)) error {
	var next atomic.Int32
	errs := make([]error, min(expertReaders, n))
	var wg sync.WaitGroup
	for w := range errs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := int(next.Add(1)) - 1; i < n && errs[w] == nil; i = int(next.Add(1)) - 1 {
				l, e, dst := expert(i)
				errs[w] = s.readExpert(w, l, e, dst)
			}
		}()
	}
	wg.Wait()
	return errors.Join(errs...)
}

// fetch makes the given experts of layer l readable for the GPU, which must have finished the experts of the layers before.
func (s *expertStore) fetch(l int, experts []int32) error {
	var cold []int32
	for _, e := range experts {
		if int(e) >= s.experts || e < 0 {
			return fmt.Errorf("expert store: layer %d: the router chose expert %d of %d", l, e, s.experts)
		}
		if s.places[l].place[e] == coldExpert {
			cold = append(cold, intconv.To[int32](l*s.experts)+e)
		}
	}
	missing, evicted, err := s.stage.claim(cold)
	if err != nil {
		return fmt.Errorf("expert store: layer %d: %w", l, err)
	}
	if len(missing) == 0 {
		return nil
	}
	for _, id := range evicted {
		s.tableShadow[id] = 0
	}
	if err := s.readExperts(len(missing), func(i int) (int, int, []byte) {
		return l, int(missing[i]) - l*s.experts, s.stage.bytes(s.stage.slot[missing[i]])[:s.places[l].unit]
	}); err != nil {
		for _, id := range missing {
			s.stage.drop(id)
		}
		return fmt.Errorf("expert store: layer %d: %w", l, err)
	}
	for _, id := range missing {
		s.tableShadow[id] = s.stage.address(s.stage.slot[id])
	}
	s.residency.fetched += uint64(len(missing))
	row := s.tableShadow[l*s.experts:][:s.experts]
	if err := s.driver.MemcpyH2D(s.table.Offset(int64(l*s.experts)*8, int64(s.experts)*8), membytes.Of(row)); err != nil {
		return fmt.Errorf("expert store: table of layer %d: %w", l, err)
	}
	return nil
}

// admit gives cold experts the places of others in host memory, which become cold. The GPU must not be reading either; uploadTable makes the change
// known to the programs.
func (s *expertStore) admit(swaps []expertSwap) error {
	if err := s.readExperts(len(swaps), func(i int) (int, int, []byte) {
		y := s.places[swaps[i].layer]
		return swaps[i].layer, swaps[i].in, y.hostPlace(y.place[swaps[i].out])
	}); err != nil {
		// The bytes of the experts that had to go may be overwritten already: they are cold now, and their places are lost.
		for _, w := range swaps {
			y := s.places[w.layer]
			y.place[w.out], y.warm = coldExpert, y.warm-1
			s.tableShadow[w.layer*s.experts+w.out] = 0
		}
		return fmt.Errorf("expert store: %w", err)
	}
	for _, w := range swaps {
		y, row := s.places[w.layer], w.layer*s.experts
		y.place[w.in], y.place[w.out] = y.place[w.out], coldExpert
		s.stage.drop(intconv.To[int32](row + w.in))
		s.tableShadow[row+w.in], s.tableShadow[row+w.out] = y.address(y.place[w.in]), 0
	}
	return nil
}

// programPiece is a part of a program; route is the router at its end, whose choice has to be in GPU-readable memory before the next piece runs.
type programPiece struct {
	prog  *gprogram.KernelProgram
	route *gprogram.VMMicroOp // nil = nothing to wait for
}

// splitRoutes cuts a program behind its routers if the store has cold experts.
func (s *expertStore) splitRoutes(prog *gprogram.KernelProgram) ([]programPiece, error) {
	if s == nil || s.stage == nil || prog == nil {
		return []programPiece{{prog: prog}}, nil
	}
	var pieces []programPiece
	ops, from := prog.Ops(), 0
	for i := range ops {
		last := i == len(ops)-1
		routed := gprogram.VMOpCode(ops[i].OpCode) == gprogram.OP_MOE_ROUTE
		if !routed && !last {
			continue
		}
		part, err := gprogram.NewProgramBuilder().AppendRaw(ops[from : i+1]...).Build()
		if err != nil {
			return nil, fmt.Errorf("splitting a program: %w", err)
		}
		piece := programPiece{prog: part}
		if routed {
			piece.route = &ops[i]
		}
		pieces, from = append(pieces, piece), i+1
	}
	return pieces, nil
}

// executePieces runs a program from splitRoutes. Between two pieces the cold experts that the router chose are fetched.
func (mr *ModelRunner) executePieces(ctx backend.DriverContext, pieces []programPiece, st gprogram.VMRuntimeState, actFloats int, bufs gengine.VMBuffers) error {
	for _, p := range pieces {
		if err := mr.vmRunner.ExecutePlanned(ctx, p.prog, st, actFloats, bufs); err != nil {
			return err
		}
		if p.route == nil {
			continue
		}
		if err := ctx.Driver.CommitDeferred(ctx.Stream); err != nil {
			return err
		}
		if err := ctx.Driver.SynchronizeDevice(); err != nil {
			return err
		}
		// The active experts and, behind them, their number lie at the end of the scratch block.
		lay := gprogram.MoEScratchLayout(int(p.route.DimM), int(p.route.DimK))
		chosen := make([]int32, lay.NActive-lay.Active+1)
		if err := ctx.Driver.MemcpyD2H(sliceAsBytes(chosen), mr.actPool.Offset(intconv.To[int64](p.route.OutOffset+lay.Active)*4, int64(len(chosen))*4)); err != nil {
			return fmt.Errorf("reading the chosen experts: %w", err)
		}
		n := int(chosen[len(chosen)-1])
		if n < 0 || n >= len(chosen) {
			return fmt.Errorf("the router of layer %d reports %d active experts", p.route.Pad[0], n)
		}
		if err := mr.experts.fetch(int(p.route.Pad[0]), chosen[:n]); err != nil {
			return err
		}
	}
	return nil
}
