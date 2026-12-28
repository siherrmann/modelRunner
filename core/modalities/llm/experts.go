package llm

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"sort"
	"strings"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
)

// expertStore holds the routed experts of a mixture-of-experts model outside the per-layer weight blobs (Recursive Flint: 47 layers x 256 experts, ~23 GB
// of Q4_1; Qwen 4: 40 x 256, 31 GB of FP8). It is the only one for all of them: how a checkpoint stores its experts is the business of an expertSource
// (expertsSource.go), in which weight format they are kept that of expertFormats (expertsFormat.go). The compiled programs reach an expert through a
// table of 64-bit device addresses, one per (layer, expert) "unit" = gate|up|down matrices back to back, so where a unit lives is a property of the
// table, not of any kernel. A layer is a weight layer: a model that passes one several times finds the same row of the table every time.
//
// Every expert has one of three places: VRAM, pinned host memory that the GPU reads in place over PCIe (expertsLayer.go), or, if both are full, the
// checkpoint file and the system's page cache (expertsCold.go). Each layer has the same number of experts in each; which ones follows their use
// (expertsResidency.go). With enough VRAM all of them are there and no host memory is taken. Where device memory is host memory, that is the only place
// besides the file.
//
// Which experts a token touches is decided on the device by the router (OP_MOE_ROUTE), which also counts uses per (layer, expert) into the usage
// buffer. The host reads those counters and rewrites table entries between decode steps; inside a step it only does so for cold experts.
type expertStore struct {
	driver    backend.GPUDriver
	layers    int
	experts   int
	topK      int              // experts per token
	visits    int              // how many routed layers a token passes
	geometry  []expertGeometry // per layer, zero for dense layers
	stored    []expertLayout   // per layer: how the checkpoint has them; geometry has the types they are kept in
	unitBytes int64            // the largest unit of any layer
	isMoE     []bool
	places    []*expertLayer // nil for dense layers
	stage     *expertStage   // where the GPU reads cold experts, nil if there are none
	source    expertSource   // the checkpoint, nil after the fill if no expert is cold

	table       backend.DevicePtr // uint64[layers*experts]
	tableShadow []uint64
	usage       backend.DevicePtr // uint32[layers*experts]
	residency   *expertResidency
}

// ExpertOptions says how the routed experts of a mixture-of-experts model are kept. The zero value is right for almost everyone.
type ExpertOptions struct {
	// VRAMBytes and HostBytes are what the experts may take of VRAM and of host memory that the GPU reads. 0 leaves it to the free memory, a negative
	// number is none.
	VRAMBytes, HostBytes int64
	// CacheDir is where the units of a large model are kept for the next load, empty for the user's cache directory.
	CacheDir string
	// CacheMinBytes is the size from which on that is done, 0 for 1 GB.
	CacheMinBytes int64
}

// expertMemory is how many bytes the experts may take in VRAM and in host memory.
type expertMemory struct{ vram, host int64 }

// expertLoad is what newExpertStore needs besides the checkpoint's contents.
type expertLoad struct {
	Options    ExpertOptions
	Quant      weightQuant
	Memory     expertMemory // see expertBudget
	Checkpoint string       // path of the checkpoint's file or directory, "" if it has none
	Verbose    bool
	Release    func() // called now and then so that the caller can drop the checkpoint's page cache, may be nil
}

// newExpertStore brings the experts of every routed layer of the checkpoint to their places and builds the pointer table. Cold experts are read from
// ex during the generation: what it reads from has to stay open until the store is closed.
func newExpertStore(driver backend.GPUDriver, ex formats.LayerWeightExtractor, cfg formats.ModelConfig, load expertLoad) (*expertStore, error) {
	s := &expertStore{
		driver: driver, layers: int(cfg.BlockCount), experts: int(cfg.RoutedExperts), topK: int(cfg.RoutedExpertsUsed),
		isMoE: make([]bool, cfg.BlockCount), places: make([]*expertLayer, cfg.BlockCount),
	}
	copy(s.isMoE, cfg.LayerIsMoE)
	for _, l := range cfg.Visits() {
		if s.isMoE[l] {
			s.visits++
		}
	}
	if err := s.load(ex, cfg, load); err != nil {
		s.close()
		return nil, err
	}
	return s, nil
}

// load is the work of newExpertStore.
func (s *expertStore) load(ex formats.LayerWeightExtractor, cfg formats.ModelConfig, load expertLoad) error {
	caps := backend.MoECapsOf(s.driver)
	switch {
	case s.visits == 0 || s.experts == 0 || s.topK == 0:
		return errors.New("expert store: the model has no routed layer")
	case s.experts > caps.MaxExperts:
		return fmt.Errorf("expert store: %d experts per layer, the kernels of %s take %d", s.experts, s.driver.Name(), caps.MaxExperts)
	}
	var err error
	if s.source, err = newExpertSource(ex, cfg); err != nil {
		return err
	}
	kernels := newExpertFormats(caps)
	if s.geometry, s.stored, err = kernels.units(s.source, s.isMoE); err != nil {
		return fmt.Errorf("expert store: %w", err)
	}
	if !caps.Gateless && slices.ContainsFunc(s.geometry, func(g expertGeometry) bool { return g.gateless }) {
		return fmt.Errorf("expert store: %s has no kernels for experts without a gate", s.driver.Name())
	}
	s.geometry = kernels.convert(s.geometry, load.Quant)
	if load.Memory.vram > 0 && !load.Quant.native { // a device with memory of its own
		s.geometry = kernels.fitInSteps(s.geometry, s.experts, load.Memory.host+load.Memory.vram-splitBytes(s.geometry))
	}
	for _, g := range s.geometry {
		s.unitBytes = max(s.unitBytes, g.unitBytes())
	}
	if load.Verbose {
		s.printFormats()
	}

	split, err := splitExperts(s.geometry, s.experts, load.Memory)
	if err != nil {
		return err
	}
	if split.cold > 0 {
		if s.stage, err = newExpertStage(s.driver, s.unitBytes, split.cold); err != nil {
			return err
		}
	}
	for l, routed := range s.isMoE {
		if !routed {
			continue
		}
		if s.places[l], err = newExpertLayer(s.driver, s.geometry[l].unitBytes(), s.experts, split.hot, split.warm); err != nil {
			return fmt.Errorf("expert store: layer %d: %w", l, err)
		}
	}
	if err := s.fill(load); err != nil {
		return err
	}
	if s.stage == nil {
		s.source.close()
		s.source = nil
	}
	if r, ok := s.driver.(backend.AddressableResidency); ok { // only the table names these buffers, no kernel argument does
		r.AddResidentBuffers(s.buffers())
	}
	if err := s.newTable(); err != nil {
		return err
	}
	s.residency = newExpertResidency(s)
	if load.Verbose {
		gb := func(perLayer int) float64 {
			return float64(int64(perLayer*countTrue(s.isMoE))*s.meanUnitBytes()) / (1 << 30)
		}
		fmt.Fprintf(os.Stderr, "[moe] expert store: %d routed layers x %d experts, up to %d KB per expert; of each layer %d in VRAM (%.1f GB), %d in host memory (%.1f GB), %d in the file (%.1f GB)\n",
			countTrue(s.isMoE), s.experts, s.unitBytes>>10, split.hot, gb(split.hot), split.warm, gb(split.warm), split.cold, gb(split.cold))
	}
	return nil
}

// newTable allocates the pointer table and the usage counters.
func (s *expertStore) newTable() (err error) {
	s.tableShadow = make([]uint64, s.layers*s.experts)
	for l, y := range s.places {
		if y == nil {
			continue
		}
		for e, place := range y.place {
			if place != coldExpert {
				s.tableShadow[l*s.experts+e] = y.address(place)
			}
		}
	}
	if s.table, err = s.driver.Alloc(int64(len(s.tableShadow)) * 8); err != nil {
		return fmt.Errorf("expert store: table: %w", err)
	}
	if err := s.uploadTable(); err != nil {
		return err
	}
	if s.usage, err = s.driver.Alloc(int64(s.layers*s.experts) * 4); err != nil {
		return fmt.Errorf("expert store: usage: %w", err)
	}
	if err := s.driver.MemcpyH2D(s.usage, make([]byte, s.layers*s.experts*4)); err != nil {
		return fmt.Errorf("expert store: usage clear: %w", err)
	}
	return nil
}

// layerBytes is the size of layer l's units.
func (s *expertStore) layerBytes(l int) int64 { return int64(s.experts) * s.geometry[l].unitBytes() }

// meanUnitBytes is the size of a unit averaged over the routed layers.
func (s *expertStore) meanUnitBytes() int64 {
	var sum int64
	for _, g := range s.geometry {
		sum += g.unitBytes()
	}
	return sum / int64(countTrue(s.isMoE))
}

// formats lists the weight formats of all layers for the graph builders, nil for a model without routed experts.
func (s *expertStore) formats() []blocks.ExpertFormat {
	if s == nil {
		return nil
	}
	out := make([]blocks.ExpertFormat, len(s.geometry))
	for l, g := range s.geometry {
		out[l] = g.ExpertFormat
	}
	return out
}

// tiered reports whether the experts are tier units (backend.MoETierUnit).
func (s *expertStore) tiered() bool {
	return s != nil && slices.ContainsFunc(s.geometry, func(g expertGeometry) bool { return g.GateUp == gprogram.QUANT_MOE_TIER })
}

// buffers are the allocations that table entries point into.
func (s *expertStore) buffers() (out []backend.DevicePtr) {
	for _, y := range s.places {
		if y != nil {
			out = append(out, y.buffers()...)
		}
	}
	if s.stage != nil {
		out = append(out, s.stage.host.device)
	}
	return out
}

// splitBytes is what sharing out the experts can cost: per layer one free place in host memory and less than one unit of unused VRAM.
func splitBytes(geometry []expertGeometry) (n int64) {
	for _, g := range geometry {
		n += 2 * g.unitBytes()
	}
	return n
}

// expertSplit is how many experts of each layer have a place in VRAM and in host memory, and how many stay in the file.
type expertSplit struct{ hot, warm, cold int }

// splitExperts shares out the experts: as many as fit go to VRAM, all of them if possible, the others to host memory. What does not fit there either
// is cold. Then the host memory also needs room for all cold experts of a layer at once.
func splitExperts(geometry []expertGeometry, experts int, memory expertMemory) (expertSplit, error) {
	var perPlace, unit int64 // one unit of every layer, the largest unit
	for _, g := range geometry {
		perPlace += g.unitBytes()
		unit = max(unit, g.unitBytes())
	}
	s := expertSplit{hot: int(min(int64(experts), memory.vram/perPlace))}
	need := func(warm int) int64 {
		return int64(hostPlaces(s.hot, warm))*perPlace + int64(experts-s.hot-warm)*unit
	}
	for s.warm = experts - s.hot; s.warm >= 0; s.warm-- {
		if need(s.warm) <= memory.host {
			s.cold = experts - s.hot - s.warm
			return s, nil
		}
	}
	return expertSplit{}, fmt.Errorf("the experts do not fit: %.1f GB of VRAM and %.1f GB of host memory are free for them, %.1f GB are missing",
		float64(memory.vram)/(1<<30), float64(memory.host)/(1<<30), float64(need(0)-memory.host)/(1<<30))
}

// swap exchanges two experts of layer l, see expertLayer.swap; uploadTable makes the change known to the programs.
func (s *expertStore) swap(l, out, in int) error {
	y := s.places[l]
	if err := y.swap(s.driver, out, in); err != nil {
		return fmt.Errorf("expert store: layer %d: %w", l, err)
	}
	for _, e := range []int{out, in} {
		s.tableShadow[l*s.experts+e] = y.address(y.place[e])
	}
	return nil
}

// uploadTable brings the pointer table to the device.
func (s *expertStore) uploadTable() error {
	if err := s.driver.MemcpyH2D(s.table, unsafe.Slice((*byte)(unsafe.Pointer(&s.tableShadow[0])), len(s.tableShadow)*8)); err != nil {
		return fmt.Errorf("expert store: table upload: %w", err)
	}
	return nil
}

// printFormats tells in which formats the experts are kept.
func (s *expertStore) printFormats() {
	count := map[string]int{}
	for l, g := range s.geometry {
		if !s.isMoE[l] {
			continue
		}
		for i, matrix := range []string{"gate/up ", "down "} {
			stored, kept := s.stored[l].typeOf(2*i), g.typeOf(2*i)
			name := weightFormatNames[stored]
			if kept != stored {
				name += " -> " + weightFormatNames[kept]
			}
			count[matrix+name]++
		}
	}
	names := make([]string, 0, len(count))
	for name, n := range count {
		names = append(names, fmt.Sprintf("%s (%d layers)", name, n))
	}
	sort.Strings(names)
	fmt.Fprintf(os.Stderr, "[moe] expert weights: %s\n", strings.Join(names, ", "))
}

func countTrue(v []bool) (n int) {
	for _, b := range v {
		if b {
			n++
		}
	}
	return
}

// close releases the experts, the table and the counters. Idempotent, and nothing to do for a model without experts.
func (s *expertStore) close() {
	if s == nil {
		return
	}
	if r, ok := s.driver.(backend.AddressableResidency); ok {
		r.RemoveResidentBuffers(s.buffers()) // before they are freed, so that no later encoder names a dead buffer
	}
	for _, y := range s.places {
		y.close(s.driver)
	}
	s.stage.close()
	if s.source != nil {
		s.source.close()
	}
	if s.table != nil {
		_ = s.driver.Free(s.table)
	}
	if s.usage != nil {
		_ = s.driver.Free(s.usage)
	}
	s.places, s.table, s.usage, s.stage, s.source = nil, nil, nil, nil, nil
}

// expertWorkspaceBytes is what has to stay free in VRAM next to the weights and the KV cache: the activations of a 2048-row prefill tile
// (routedTileBytes), graph workspace, and what the desktop and other programs hold. Windows does not refuse memory beyond that, it moves
// allocations into system memory: with 1.6 GB left free the activations went there, and prefill ran at half its speed.
const expertWorkspaceBytes = 1950 << 20

// expertBudget is the memory the experts may take. In VRAM it is what is free now, less what this model still allocates (reserved: its KV cache, dense
// layers that move into VRAM later) and the workspace of a generation; gpuLimitMB > 0 is a budget for the whole model, its dense layers in VRAM
// (resident) included. A device that does not report its memory has none of its own. In host memory it is pinnable, what the GPU may still be given.
func expertBudget(driver backend.GPUDriver, options ExpertOptions, gpuLimitMB int, resident, reserved, pinnable int64) expertMemory {
	m := expertMemory{host: pinnable}
	if mi, ok := driver.(backend.MemoryInfoer); ok {
		free, _ := mi.FreeMemory()
		m.vram = free - reserved - expertWorkspaceBytes
	}
	if options.VRAMBytes != 0 {
		m.vram = options.VRAMBytes
	}
	if gpuLimitMB > 0 {
		m.vram = min(m.vram, int64(gpuLimitMB)<<20-resident-reserved-expertWorkspaceBytes)
	}
	if options.HostBytes != 0 {
		m.host = options.HostBytes
	}
	const most = 1 << 61 // unlimited, and the sum of both does not overflow
	return expertMemory{vram: min(most, max(0, m.vram)), host: min(most, max(0, m.host))}
}

// routedTileBytes is what a prefill tile of 2048 rows needs in VRAM for its activations, with room to spare.
const routedTileBytes = 1200 << 20

// routedTile is the largest prefill tile of a routed model in rows, and the rows whose work costs as much as a tile does whatever its size. Every tile
// streams all experts it touches once, over PCIe when they are not in VRAM, so big tiles win (Flint, 7.4k prompt: 385 tok/s at 512 rows, 528 at
// 1024, 648 at 2048). They are taken when their activations fit into the free VRAM, the pool of an earlier tile included.
//
// Inkling 2 and Qwen 4 stay at 512 rows whatever the memory allows. Measured on Metal with Inkling 2 Mini at 2000 tokens: 48.7 tok/s at 128 rows, 53.9
// at 512, 44.0 at 1088. The experts want a wide tile, but the cost of the attention grows with rows x key range, and past 512 rows that wins.
func (mr *ModelRunner) routedTile() (maxRows, fixedRows int) {
	cfg := mr.Extractor.GetModelConfig()
	if cfg.Inkling != nil || cfg.Qwen4 != nil {
		return 512, 384
	}
	if mi, ok := mr.Gpuer.Driver.(backend.MemoryInfoer); ok {
		if free, _ := mi.FreeMemory(); free+int64(mr.actPoolSize) <= routedTileBytes {
			return 512, 384
		}
	}
	return 2048, 1536
}
