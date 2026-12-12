package llm

import (
	"fmt"
	"os"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
)

// expertStore holds the routed experts of a mixture-of-experts model (Recursive Flint: 47 layers x 256 experts,
// ~23 GB of Q4_1) outside the per-layer weight blobs. The compiled programs reach an expert through a table of
// 64-bit device addresses, one per (layer, expert) "unit" = gate|up|down matrices back to back, so where a unit
// lives is a property of the table, not of any kernel:
//
//   - host: every unit is kept in pinned host memory that the GPU reads in place over PCIe (zero copy), the
//     whole model fits in system RAM and nothing has to be streamed per layer;
//   - resident: units promoted into the VRAM slot pool (expertCache) are read at memory bandwidth instead.
//
// Which experts a token touches is decided on the device by the router (OP_MOE_ROUTE), which also counts uses per
// (layer, expert) into the usage buffer; the host policy only ever reads those counters and rewrites table entries
// between decode chunks, never inside a step.
type expertStore struct {
	driver    backend.GPUDriver
	layers    int
	experts   int
	matBytes  int64
	unitBytes int64
	isMoE     []bool

	hostBufs [][]byte            // per layer: experts*unitBytes, nil for dense layers
	hostPtrs []backend.DevicePtr // per layer: device-visible address of hostBufs[l]
	hostOnly []backend.DevicePtr // CPU / unified-memory platforms: driver allocations that are their own host memory
	vram     []bool              // per layer: the whole layer is permanently resident in VRAM (it did not fit the pinned-memory budget)

	table       backend.DevicePtr // uint64[layers*experts]
	tableShadow []uint64
	usage       backend.DevicePtr // uint32[layers*experts]

	pinned      bool
	hostSize    int64
	pinnedAlloc []bool // per layer: hostBufs[l] is driver-owned pinned memory (backend.PinnedAllocator), freed by close
	cache       *expertCache

	// inkling: the checkpoint stores each layer's experts as one fused gate|up tensor (ffn_gate_up_exps, [E][2*FF][H]) and
	// a down tensor ([E][H][FF]) in any ggml format; the store requantizes them to the Q4_1 units the expert kernels read
	// (see experts_inkling.go). hidden / expertFF are H and FF.
	inkling          bool
	hidden, expertFF int
	// qwen4: the checkpoint stores every expert's gate, up and down as tensors of their own (experts_qwen4.go).
	qwen4 bool
	// tier: the units are backend.MoETierUnit (a header naming each projection's ternary format), copied as the
	// ternary GGUF stores them (experts_qwen4.go); unitBytes is then the largest unit, matBytes the largest matrix.
	tier qwen4TierSource
}

// expertUnitGeometry derives the per-expert matrix size from the first routed layer's tensors.
func expertUnitGeometry(ex formats.LayerWeightExtractor, cfg formats.ModelConfig) (matBytes int64, err error) {
	if cfg.Inkling != nil {
		return inklingExpertGeometry(ex, cfg)
	}
	if _, tier := ex.(qwen4TierSource); cfg.Qwen4 != nil && tier {
		m, _, err := qwen4TierGeometry(cfg)
		return m, err
	}
	if cfg.Qwen4 != nil {
		return qwen4ExpertGeometry(ex, cfg)
	}
	for l := 0; l < int(cfg.BlockCount); l++ {
		if l >= len(cfg.LayerIsMoE) || !cfg.LayerIsMoE[l] {
			continue
		}
		gate, ok1 := ex.GetTensorInfo(fmt.Sprintf("blk.%d.ffn_gate_exps.weight", l))
		up, ok2 := ex.GetTensorInfo(fmt.Sprintf("blk.%d.ffn_up_exps.weight", l))
		down, ok3 := ex.GetTensorInfo(fmt.Sprintf("blk.%d.ffn_down_exps.weight", l))
		if !ok1 || !ok2 || !ok3 {
			return 0, fmt.Errorf("layer %d: routed expert tensors (ffn_{gate,up,down}_exps.weight) are missing", l)
		}
		for _, t := range []formats.TensorInfo{gate, up, down} {
			if t.Type != 3 {
				return 0, fmt.Errorf("layer %d: expert tensor %s has ggml type %d; only Q4_1 (3) experts are supported", l, t.Name, t.Type)
			}
		}
		E := int64(cfg.RoutedExperts)
		if int64(len(gate.Data))%E != 0 || len(gate.Data) != len(up.Data) || len(gate.Data) != len(down.Data) {
			return 0, fmt.Errorf("layer %d: expert tensors disagree in size (gate %d up %d down %d, %d experts)", l, len(gate.Data), len(up.Data), len(down.Data), E)
		}
		return int64(len(gate.Data)) / E, nil
	}
	return 0, fmt.Errorf("no routed layer found")
}

// newExpertStore repacks every routed layer of the checkpoint into unit-contiguous host memory, registers it with
// the driver for zero-copy GPU reads and builds the pointer table. release is called periodically with the layers
// done so far so the caller can drop the checkpoint's page cache while copying.
func newExpertStore(driver backend.GPUDriver, ex formats.LayerWeightExtractor, cfg formats.ModelConfig, verbose bool, release func()) (*expertStore, error) {
	matBytes, err := expertUnitGeometry(ex, cfg)
	if err != nil {
		return nil, err
	}
	unitBytes := 3 * matBytes
	tier, _ := ex.(qwen4TierSource)
	if cfg.Qwen4 == nil {
		tier = nil
	}
	if tier != nil {
		_, unitBytes, _ = qwen4TierGeometry(cfg)
	}
	s := &expertStore{
		driver: driver, layers: int(cfg.BlockCount), experts: int(cfg.RoutedExperts), tier: tier,
		matBytes: matBytes, unitBytes: unitBytes,
		isMoE:   make([]bool, cfg.BlockCount),
		inkling: cfg.Inkling != nil, qwen4: cfg.Qwen4 != nil, hidden: int(cfg.EmbeddingDim), expertFF: int(cfg.RoutedExpertFF),
	}
	copy(s.isMoE, cfg.LayerIsMoE)
	s.hostBufs = make([][]byte, s.layers)
	s.hostPtrs = make([]backend.DevicePtr, s.layers)
	s.hostOnly = make([]backend.DevicePtr, s.layers)
	s.vram = make([]bool, s.layers)
	s.pinnedAlloc = make([]bool, s.layers)

	_, canPin := driver.(backend.AsyncCopier)
	_, hasHostPtr := driver.(interface {
		HostDevicePtr(b []byte) (backend.DevicePtr, bool)
	})
	_, hasPinnedAlloc := driver.(backend.PinnedAllocator)
	s.pinned = (canPin && hasHostPtr) || hasPinnedAlloc
	layerBytes := int64(s.experts) * s.unitBytes

	// The Windows HIP runtime stops accepting pinned host memory at roughly 36.5%% of physical RAM (22.5 GiB of 61.6 GiB; past
	// that the next copy fails with code 719 and the process aborts), so pin only up to 32%% (re-measured 2026-10-24 with hipHostMalloc: 21.1 GiB of 61.6 GiB ran, 21.56 GiB aborted) and keep the remaining
	// layers resident in VRAM instead.
	pinBudget := int64(1) << 62
	if s.pinned {
		if ram := totalPhysicalBytes(); ram > 0 {
			pinBudget = int64(float64(ram) * 0.32)
		}
		if moePinBytes >= 0 {
			pinBudget = moePinBytes
		}
	}

	// Allocate one host buffer per routed layer and fill them from the checkpoint (or the repacked cache file),
	// see experts_load.go.
	if err := s.allocAndFill(ex, layerBytes, pinBudget, verbose, release); err != nil {
		s.close()
		return nil, err
	}

	// Pointer table (all entries point at the host copy) and the usage counters.
	s.tableShadow = make([]uint64, s.layers*s.experts)
	for l := 0; l < s.layers; l++ {
		if !s.isMoE[l] {
			continue
		}
		base := uint64(expertUnitAddress(s.hostPtrs[l]))
		for e := 0; e < s.experts; e++ {
			s.tableShadow[l*s.experts+e] = base + uint64(e)*uint64(s.unitBytes)
		}
	}
	// The expert kernels reach a unit only by dereferencing its table entry, so these slabs are an argument to no
	// kernel and are resident on no encoder unless the driver is told about them (backend.AddressableResidency).
	s.declareResident()
	s.table, err = driver.Alloc(int64(len(s.tableShadow)) * 8)
	if err != nil {
		return nil, fmt.Errorf("expert store: table: %w", err)
	}
	if err := driver.MemcpyH2D(s.table, unsafe.Slice((*byte)(unsafe.Pointer(&s.tableShadow[0])), len(s.tableShadow)*8)); err != nil {
		return nil, fmt.Errorf("expert store: table upload: %w", err)
	}
	s.usage, err = driver.Alloc(int64(s.layers*s.experts) * 4)
	if err != nil {
		return nil, fmt.Errorf("expert store: usage: %w", err)
	}
	if err := driver.MemcpyH2D(s.usage, make([]byte, s.layers*s.experts*4)); err != nil {
		return nil, fmt.Errorf("expert store: usage clear: %w", err)
	}
	if verbose {
		mode := "host memory"
		if s.pinned {
			mode = "pinned host memory, read in place by the GPU"
		}
		fmt.Fprintf(os.Stderr, "[moe] expert store: %d routed layers x %d experts, %d KB per expert, %.1f GB in %s\n",
			countTrue(s.isMoE), s.experts, s.unitBytes>>10, float64(s.hostSize)/(1<<30), mode)
	}
	return s, nil
}

// expertUnitAddress is the address the expert kernels dereference for a layer's unit slab. CUDA and ROCm device
// pointers are plain addresses in the GPU's own space, so RawPointer is already right there. Metal buffers are not:
// RawPointer is the CPU virtual address of the shared allocation, while a shader dereferencing a 64-bit table entry
// needs the buffer's gpuAddress, which is a different number. Writing the CPU address into the table makes every
// expert read land somewhere unmapped, and the GPU returns zeros instead of faulting -- which is why a model whose
// FFN is entirely routed still produced fluent-looking logits of a single token.
func expertUnitAddress(p backend.DevicePtr) uintptr {
	if g, ok := p.(interface{ GPUAddress() uintptr }); ok {
		if a := g.GPUAddress(); a != 0 {
			return a
		}
	}
	return p.RawPointer()
}

// unitBuffers lists the allocations the table entries address, for the compiled program's residency list
// (gengine.VMBuffers.MoEUnits). Pinned host ranges are not driver allocations and need no declaring.
func (s *expertStore) unitBuffers() []backend.DevicePtr {
	if s == nil {
		return nil
	}
	seen := map[uintptr]bool{}
	var out []backend.DevicePtr
	add := func(p backend.DevicePtr) {
		if p == nil || p.Uintptr() == 0 || seen[p.Uintptr()] {
			return
		}
		seen[p.Uintptr()] = true
		out = append(out, p)
	}
	for l := 0; l < s.layers; l++ {
		if s.isMoE[l] {
			add(s.hostPtrs[l])
		}
	}
	if s.cache != nil {
		for _, p := range s.cache.slotBuffers() {
			add(p)
		}
	}
	return out
}

// declareResident tells the driver about every buffer the table addresses, and is called again whenever a table
// entry starts pointing somewhere new (the VRAM slot pool). Idempotent.
func (s *expertStore) declareResident() {
	if r, ok := s.driver.(backend.AddressableResidency); ok {
		r.AddResidentBuffers(s.unitBuffers())
	}
}

// undeclareResident drops them again; it must run before the buffers are freed, so no later encoder names a dead
// buffer.
func (s *expertStore) undeclareResident() {
	if r, ok := s.driver.(backend.AddressableResidency); ok {
		r.RemoveResidentBuffers(s.unitBuffers())
	}
}

func countTrue(v []bool) (n int) {
	for _, b := range v {
		if b {
			n++
		}
	}
	return
}

// close releases the table/usage buffers, the VRAM cache and the pinned host ranges (driver-owned allocations are freed
// here; ranges of a driver without PinnedAllocator stay registered until the driver closes). Idempotent.
func (s *expertStore) close() {
	if s == nil {
		return
	}
	s.undeclareResident()
	s.cache.close()
	for _, p := range s.hostOnly {
		if p != nil {
			_ = s.driver.Free(p)
		}
	}
	for l, v := range s.vram {
		if v && s.hostPtrs[l] != nil {
			_ = s.driver.Free(s.hostPtrs[l])
		}
	}
	if s.table != nil {
		_ = s.driver.Free(s.table)
	}
	if s.usage != nil {
		_ = s.driver.Free(s.usage)
	}
	if pa, ok := s.driver.(backend.PinnedAllocator); ok {
		for l, own := range s.pinnedAlloc {
			if own && s.hostBufs[l] != nil {
				_ = pa.FreePinned(s.hostBufs[l])
				s.hostBufs[l], s.hostPtrs[l], s.pinnedAlloc[l] = nil, nil, false
			}
		}
	}
	s.hostOnly, s.table, s.usage = nil, nil, nil
}

// moeCacheSlots, when not negative, fixes the VRAM expert cache at that many slots instead of sizing it from free memory,
// and moePinBytes, when not negative, replaces the pinned host memory budget of the routed layers. Production leaves both
// at -1; they are variables so the tests can reach the cache and the VRAM-resident layers of a tiny checkpoint.
var (
	moeCacheSlots       = -1
	moePinBytes   int64 = -1
)

// autoCache sizes the VRAM expert cache from what is free after the dense weights are resident, keeping `reserve`
// bytes for the KV pool, activations and graph workspace of a generation. It is best effort: any failure leaves the
// store host-only, which is slower but correct.
func (s *expertStore) autoCache(verbose bool, gpuLimitMB int) {
	if s == nil || s.cache != nil {
		return
	}
	var bytes int64
	if moeCacheSlots >= 0 {
		bytes = int64(moeCacheSlots) * s.unitBytes
	} else if mi, ok := s.driver.(backend.MemoryInfoer); ok {
		free, total := mi.FreeMemory()
		reserve := int64(2800) << 20 // KV pool (<= 1 GB at the default budget), activations, graph workspace + headroom for other apps
		if r := total / 6; r > reserve {
			reserve = r
		}
		bytes = free - reserve
	}
	if gpuLimitMB > 0 {
		// --gpu-limit-mb is a budget for the whole model: the dense weights, KV pool and workspace come first
		if capBytes := (int64(gpuLimitMB) << 20) - (3 << 30); capBytes < bytes {
			bytes = capBytes
		}
	}
	if bytes <= 0 {
		return
	}
	if err := s.newExpertCache(bytes); err != nil {
		fmt.Fprintf(os.Stderr, "[moe] no VRAM expert cache: %v\n", err)
		return
	}
	if (verbose) && s.cache != nil {
		fmt.Fprintf(os.Stderr, "[moe] VRAM expert cache: %d slots (%.1f GB), %.0f%% of the routed experts\n", s.cache.slots,
			float64(int64(s.cache.slots)*s.unitBytes)/(1<<30), 100*float64(s.cache.slots)/float64(countTrue(s.isMoE)*s.experts))
	}
}
