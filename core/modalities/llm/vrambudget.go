package llm

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// vrambudget.go (baseline/StreamAttn-report.md, part 2): the ONE rule that decides how much of the largest model lives in VRAM.
//
//  1. Budget = the VRAM that is free (plus what the big model already holds, see VRAMInput.ResidentBytes) minus VRAMSafetyBytes.
//  2. Every other model that runs on the device (the small ones: embedder, entity model, ...) is reserved COMPLETELY and FIRST (VRAMInput.Small).
//  3. The big model (the decoding model) gets the rest: its fixed part (KV pool, scratch -- VRAMInput.FixedBytes) first, then its layers, front to back, as many as fit
//     together with the two staging slots of the streaming path (gkvcache.PlanResidence). The remaining layers stay in host memory and are streamed.
//  4. If everything fits nothing is streamed.
//
// Streaming switches on by itself when the big model does not fit; there is no flag for it. The override is RunnerOptions.GPULimitMB (an explicit limit for the layer bytes
// of the model), which skips this rule. The function is pure (sizes in, plan out); the callers read the sizes: NewModelRunner (a runner that is opened with the
// whole card to itself), modelmanager.Manager.sizeArenaFor (the coder: the decoding model switches, the small models stay).

const (
	// VRAMSafetyBytes is the slice of the card the plan never uses. Windows/WDDM silently demotes allocations to system memory once a process's working set gets close to what
	// is free (on a 16 GB card decode drops ~1.6x when the total footprint comes within ~0.6 GB of the free memory, measured for the old automatic residence plan), and the
	// desktop takes its own small allocations at any time. RunnerOptions.VRAMSafetyMB overrides it.
	VRAMSafetyBytes int64 = 800 << 20
	// VRAMScratchBytes is what a model allocates on top of its weights and KV pool: activation pools, the prefill scratch, recurrent-state pools and compiled-program buffers
	// (measured ~0.35 GB on Qwen3.5-27B, rounded up). It is part of VRAMInput.FixedBytes of the big model.
	VRAMScratchBytes int64 = 512 << 20
	// VRAMHostFraction is the share of the installed RAM the streamed part of a model may take: the cold layers live in host memory (and are pinned for DMA as far as the
	// platform lets). The Windows pinned-memory cap is stricter than free RAM (baseline: one process pinning more than ~21.5 GiB of 61 GiB aborts at load, the
	// Flint expert store therefore pins 32 % at most); a streamed model that needs more host RAM than this is refused with a message instead of hanging the machine.
	VRAMHostFraction = 0.70
)

// ErrVRAMPlan is returned when even the smallest residency (three layers and the two staging slots) does not fit in what the small models leave, or when the streamed part
// does not fit in host RAM.
var ErrVRAMPlan = errors.New("vram plan")

// VRAMSmall is a model that shares the device with the big one and is kept completely in VRAM. Bytes is its footprint (weights plus its own scratch); Loaded says that the
// footprint is already allocated, so the free memory the plan starts from does not contain it any more and it is not reserved a second time.
type VRAMSmall struct {
	Name   string
	Bytes  int64
	Loaded bool
}

// VRAMInput is everything PlanVRAM needs. Sizes are bytes.
type VRAMInput struct {
	// FreeBytes / TotalBytes are the device memory now (backend.MemoryInfoer); TotalBytes is only reported.
	FreeBytes, TotalBytes int64
	// SafetyBytes overrides VRAMSafetyBytes when > 0.
	SafetyBytes int64
	// Small are the other models of the device, reserved first.
	Small []VRAMSmall
	// LayerBytes are the packed weight bytes of every layer of the big model, in layer order.
	LayerBytes []int64
	// ResidentBytes are layer bytes of the big model that are already in VRAM (a floor load): FreeBytes does not contain them, the plan counts them as its own.
	ResidentBytes int64
	// FixedBytes are what the big model still allocates besides its layers: KV pool and VRAMScratchBytes.
	FixedBytes int64
	// HostBytes is the installed host RAM (0: not checked).
	HostBytes int64
}

// VRAMPlan is the result: how the budget is split and how many layers of the big model are resident.
type VRAMPlan struct {
	FreeBytes, TotalBytes int64
	SafetyBytes           int64
	Budget                int64 // FreeBytes + ResidentBytes - SafetyBytes
	SmallReserved         int64 // the Bytes of the small models that are not loaded yet
	SmallLoaded           int64 // the Bytes of the small models that already are (informational: not part of FreeBytes any more)
	FixedBytes            int64
	LayerBudget           int64 // what is left for the layers of the big model (staging slots included)
	NumLayers             int
	NumResident           int
	ResidentLayerBytes    int64
	SlotBytes             int64 // size of one of the two staging slots (0 when nothing is streamed)
	StreamedLayers        int
	StreamedBytes         int64 // host RAM the streamed layers need
	small                 []VRAMSmall
}

// Streaming reports that part of the big model stays in host memory.
func (p VRAMPlan) Streaming() bool { return p.StreamedLayers > 0 }

// ArenaBytes is the VRAM the resident layers beyond the first `floorBytes` of layer bytes take: the size the shared weight arena needs for a model that was loaded at a floor.
func (p VRAMPlan) ArenaBytes(floorBytes int64) int64 { return max(p.ResidentLayerBytes-floorBytes, 0) }

// String is the one log line of the plan.
func (p VRAMPlan) String() string {
	gb := func(b int64) float64 { return float64(b) / (1 << 30) }
	var sm strings.Builder
	for _, s := range p.small {
		if sm.Len() > 0 {
			sm.WriteString(", ")
		}
		state := "reserved"
		if s.Loaded {
			state = "loaded"
		}
		fmt.Fprintf(&sm, "%s %.2f GB %s", s.Name, gb(s.Bytes), state)
	}
	if sm.Len() == 0 {
		sm.WriteString("none")
	}
	line := fmt.Sprintf("[VRAM] budget %.2f GB (free %.2f of %.2f GB, safety %.2f GB); small models: %s; big model: fixed %.2f GB (KV + scratch), %d/%d layers resident (%.2f GB)",
		gb(p.Budget), gb(p.FreeBytes), gb(p.TotalBytes), gb(p.SafetyBytes), sm.String(), gb(p.FixedBytes), p.NumResident, p.NumLayers, gb(p.ResidentLayerBytes))
	if p.Streaming() {
		line += fmt.Sprintf(", %d streamed (%.2f GB host RAM, 2 staging slots of %.0f MB)", p.StreamedLayers, gb(p.StreamedBytes), float64(p.SlotBytes)/(1<<20))
	} else {
		line += ", nothing streamed"
	}
	return line
}

// PlanVRAM applies the rule above. It never returns a plan that streams more than needed: if the layers fit, NumResident is all of them.
func PlanVRAM(in VRAMInput) (VRAMPlan, error) {
	p := VRAMPlan{FreeBytes: in.FreeBytes, TotalBytes: in.TotalBytes, SafetyBytes: in.SafetyBytes, FixedBytes: in.FixedBytes, NumLayers: len(in.LayerBytes), small: in.Small}
	if p.SafetyBytes <= 0 {
		p.SafetyBytes = VRAMSafetyBytes
	}
	for _, s := range in.Small {
		if s.Loaded {
			p.SmallLoaded += s.Bytes
		} else {
			p.SmallReserved += s.Bytes
		}
	}
	p.Budget = in.FreeBytes + in.ResidentBytes - p.SafetyBytes
	p.LayerBudget = p.Budget - p.SmallReserved - in.FixedBytes
	var total int64
	for _, b := range in.LayerBytes {
		total += b
	}
	if total <= p.LayerBudget {
		p.NumResident, p.ResidentLayerBytes = len(in.LayerBytes), total
		return p, nil
	}
	if len(in.LayerBytes) == 0 {
		return p, nil
	}
	rp, err := gkvcache.PlanResidence(in.LayerBytes, 0, max(p.LayerBudget, 1), 0)
	if err != nil {
		return p, fmt.Errorf("%w: %s: the layers of the model need %.2f GB, the budget leaves %.2f GB for them (free %.2f GB - safety %.2f GB - small models %.2f GB - KV and scratch %.2f GB): %v",
			ErrVRAMPlan, p, float64(total)/(1<<30), float64(p.LayerBudget)/(1<<30), float64(in.FreeBytes)/(1<<30), float64(p.SafetyBytes)/(1<<30),
			float64(p.SmallReserved)/(1<<30), float64(in.FixedBytes)/(1<<30), err)
	}
	p.NumResident, p.ResidentLayerBytes, p.SlotBytes = rp.NumResident, rp.ResidentBytes, rp.SlotBytes
	p.StreamedLayers = p.NumLayers - p.NumResident
	p.StreamedBytes = total - p.ResidentLayerBytes
	if in.HostBytes > 0 {
		if limit := int64(float64(in.HostBytes) * VRAMHostFraction); p.StreamedBytes > limit {
			return p, fmt.Errorf("%w: the streamed part of the model needs %.2f GB of host RAM, but at most %.2f GB (%.0f %% of the installed %.2f GB) may be used for it: %s",
				ErrVRAMPlan, float64(p.StreamedBytes)/(1<<30), float64(limit)/(1<<30), VRAMHostFraction*100, float64(in.HostBytes)/(1<<30), p)
		}
	}
	return p, nil
}

// SmallModelBytes is the footprint of a small model whose weights take weightBytes of device memory under the weight-format rule
// (core.EstimateTensorBytes sums that per tensor; SmallModelFromDir reads the checkpoint headers): the weights plus an eighth for the allocator, plus
// 320 MB for activations, the compiled programs and the model's own device context (measured: EmbeddingGemma 2 -- 0.95 GB of allocations, of which 0.17 GB
// activations, plus 0.16 GB context). The estimate and the loaders share one rule, so it moves with them.
func SmallModelBytes(weightBytes int64) int64 { return weightBytes + weightBytes/8 + 320<<20 }

// PhysicalMemoryBytes is the installed host RAM (0 when unknown), for VRAMInput.HostBytes.
func PhysicalMemoryBytes() int64 { return intconv.To[int64](totalPhysicalBytes()) }

// SmallModelFromDir is the VRAMSmall of a model whose weights are the .safetensors / .gguf / .onnx files in dir (or the one file dir names): the device bytes of every tensor come from the weight-format rule (core.EstimateTensorBytes, read from the checkpoint headers), an .onnx file counts as its size; loaded says that its
// footprint is in VRAM already. An unreadable or empty folder gives Bytes 0.
// lazyTowerPrefixes name the tensors of a small model that are loaded only when first used (the vision and audio towers of the multimodal
// embedder, modalities/embed: gemma2Embedder builds them on the first image / audio input); the budget reserves the always-resident rest.
var lazyTowerPrefixes = []string{"vision_tower.", "audio_tower.", "embed_vision.", "embed_audio."}

func lazyTower(name string) bool {
	for _, p := range lazyTowerPrefixes {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return false
}

func SmallModelFromDir(name, dir string, loaded bool) VRAMSmall {
	var sum int64
	add := func(p string, fileSize int64) {
		switch strings.ToLower(filepath.Ext(p)) {
		case ".safetensors":
			if r, err := safetensors.ParseFile(p); err == nil {
				for n, ti := range r.Tensors() {
					if lazyTower(n) {
						continue
					}
					sum += core.EstimateTensorBytes(n, ti.Type, ti.Dims, true, intconv.To[int64](ti.SizeInBytes))
				}
				_ = r.Close()
				return
			}
			sum += fileSize
		case ".gguf":
			if r, err := gguf.ParseFileWithDirectDisk(p, false); err == nil {
				for n, ti := range r.Tensors() {
					sum += core.EstimateTensorBytes(n, ti.Type, ti.Dims, false, intconv.To[int64](ti.SizeInBytes))
				}
				_ = r.Close()
				return
			}
			sum += fileSize
		case ".onnx":
			sum += fileSize
		}
	}
	if fi, err := os.Stat(dir); err == nil && !fi.IsDir() {
		add(dir, fi.Size())
	} else if err == nil {
		_ = filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return nil
			}
			if fi, err := d.Info(); err == nil {
				add(p, fi.Size())
			}
			return nil
		})
	}
	if sum == 0 {
		return VRAMSmall{Name: name, Loaded: loaded}
	}
	return VRAMSmall{Name: name, Bytes: SmallModelBytes(sum), Loaded: loaded}
}
