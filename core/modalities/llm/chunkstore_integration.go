package llm

import (
	"fmt"
	"os"
	"slices"
	"sync"
	"time"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/kvcache/chunkstore"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/graph/kvlayout"
)

// chunkstore_integration.go: the persistent prefix cache. The in-memory prefix
// cache (prefixcache.go) keeps the KV of recent sequences in the device pool;
// this adds a content-addressed store on NVMe (gpuer/core/engine/kvcache/chunkstore) behind it, so a
// NEW PROCESS that sees a prompt whose prefix an earlier process prefilled loads
// that prefix's KV from disk instead of prefilling it.
//
// What is stored: the K/V of every complete 256-token chunk of a finished
// prefill, post-RoPE, as raw pool bytes (fp32, q8_0 or q4_1 blocks), per layer
// and KV head, keyed by a chain hash of the tokens and a fingerprint of the model
// (weights identity, config, RoPE, KV format, platform). Reuse is bit-exact:
// the loaded bytes are the bytes a full prefill wrote.
//
// The hooks in GenerateBatched are three: chunkBegin (after the prefix-cache
// plan: look the prompt up and start reading the chunks in the background),
// chunkLoad (after the pool exists: install the chunks into the row region) and
// chunkPersist (after prefill: write the new chunks behind). Everything moves as
// bytes through the driver; there is no CPU math.
//
// Supported: attention-only models with a full or sliding-window ring KV cache
// (LLaMA family, Gemma-4: the ring layers keep only the window the resume point
// needs, see chunkstore.PutOpts.Written). Refused (normal prefill, with the
// reason in LastChunkReuse): a runner with a LoRA adapter, image-bearing
// requests, and hybrid recurrent (DeltaNet) models, whose state needs a
// checkpoint at the exact resume position.

// ChunkReuseInfo describes what the chunk store did in the most recent call.
type ChunkReuseInfo struct {
	Enabled         bool
	Refused         string // why the store was not used (empty when it was)
	Rows            int
	TokensLoaded    int // prompt tokens taken from the store (not prefilled)
	Chained         int // chunks the store held chained from the start (before admission/resume cuts)
	LoadWait        time.Duration
	BytesRead       int64
	BytesHost       int64
	BytesInstalled  int64
	WaitRead        time.Duration // time the install loop was blocked on disk reads
	Install         time.Duration // time spent writing layers into the device pool
	LookupDur       time.Duration
	PersistDur      time.Duration
	PersistedTokens int
	FreeChunks      int // free chunks loaded at their place in a prompt (not prefilled)
	FreeTokens      int
	FreeRepaired    int // tokens of those chunks recomputed through every layer (seam repair)
	FreeInstall     time.Duration
	FreeRefused     string
	Err             error
}

type chunkIntegration struct {
	store     *chunkstore.Store
	modelPath string
	mu        sync.Mutex
	fileID    [32]byte
	haveID    bool
	last      ChunkReuseInfo
	geoms     map[chunkGeomKey]*chunkstore.Geometry
	freeNext  int // PutFreeChunk in progress: tokens of row 0 to store as a free chunk
	freeLead  int // PutFreeChunk: lead tokens in front of the chunk in that call
	stageMu   sync.Mutex
	stage     *kvStage
}

type chunkGeomKey struct {
	slots int
	quant string
}

// ChunkStore returns the runner chunk store (nil when it is off).
func (mr *ModelRunner) ChunkStore() *chunkstore.Store { return mr.chunk.store }

// LastChunkReuse reports the chunk store activity of the most recent call.
func (mr *ModelRunner) LastChunkReuse() ChunkReuseInfo {
	mr.chunk.mu.Lock()
	defer mr.chunk.mu.Unlock()
	return mr.chunk.last
}

func (mr *ModelRunner) setChunkInfo(f func(*ChunkReuseInfo)) {
	mr.chunk.mu.Lock()
	f(&mr.chunk.last)
	mr.chunk.mu.Unlock()
}

// initChunkStore opens the store named by the options and makes the runner use
// the prefix cache (one region unless KVCacheSeqs asks for more).
func (mr *ModelRunner) initChunkStore(modelPath string, o RunnerOptions) {
	if o.ChunkStoreDir == "" {
		return
	}
	cfg := chunkstore.Config{
		Dir: o.ChunkStoreDir, MaxDiskBytes: o.ChunkStoreMaxBytes, HostBudgetBytes: o.ChunkStoreHostBytes, Direct: o.ChunkStoreDirect,
	}
	cfg.GPUFlops, cfg.DiskBps, cfg.HostBps = mr.chunkPerfPriors(o)
	if ac, ok := mr.Gpuer.Driver.(backend.AsyncCopier); ok && o.ChunkStorePin {
		cfg.PinHost = ac.PinHost
	}
	st, err := chunkstore.Open(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[chunk-store] disabled: %v\n", err)
		return
	}
	mr.chunk = chunkIntegration{store: st, modelPath: modelPath, geoms: map[chunkGeomKey]*chunkstore.Geometry{}}
	// Allocate and pin the staging buffers now, at model load, instead of on the first request.
	mr.acquireStage().release()
	if mr.kvCacheSeqs == 0 {
		mr.kvCacheSeqs = 1
	}
}

func (mr *ModelRunner) closeChunkStore() {
	if mr.chunk.stage != nil && mr.Gpuer != nil && mr.Gpuer.Driver != nil {
		_ = mr.Gpuer.Driver.Free(mr.chunk.stage.dev)
		mr.chunk.stage.freeHost()
		mr.chunk.stage = nil
	}
	if mr.chunk.store != nil {
		_ = mr.chunk.store.Close()
		mr.chunk.store = nil
	}
}

// chunkFingerprint hashes everything that makes stored KV valid for this runner
// and KV format: the weights file identity (size, GGUF metadata -- hyper
// parameters, vocabulary, RoPE -- and sampled tensor bytes, not the mtime), the
// resolved model config (per-layer heads, head dims, RoPE thetas, windows,
// shared-KV layers), the weight quantization, the KV format, and the platform
// (kernels of two backends round differently, so KV is only bit-exact within one).
func (mr *ModelRunner) chunkFingerprint(kvq string, cfg formats.ModelConfig) chunkstore.Fingerprint {
	ci := &mr.chunk
	if !ci.haveID {
		if id, err := chunkstore.FileIdentity(ci.modelPath, 0); err == nil {
			ci.fileID, ci.haveID = id, true
		}
	}
	b := chunkstore.NewFingerprint("gpuer-kv-v1")
	b.Bytes("weights", ci.fileID[:])
	if !ci.haveID {
		b.Str("weights-path", ci.modelPath)
	}
	b.Str("arch", cfg.Architecture).Int("blocks", int64(cfg.BlockCount)).Int("emb", int64(cfg.EmbeddingDim))
	b.Int("heads", int64(cfg.HeadCount)).Int("kvheads", int64(cfg.KVHeadCount)).Int("headdim", int64(cfg.HeadDim)).Int("gheaddim", int64(cfg.GlobalHeadDim))
	b.Str("layers", fmt.Sprint(cfg.LayerHeadCounts, cfg.LayerKVHeadCounts, cfg.LayerHeadDims, cfg.LayerRotaryDims, cfg.LayerRoPEThetas, cfg.LayerIsSWA, cfg.LayerIsLinearAttn))
	b.Float("rope", float64(cfg.RopeTheta)).Float("rotfrac", float64(cfg.PartialRotaryFactor)).Float("scale", float64(cfg.ScalingFactor))
	b.Int("window", int64(cfg.SlidingWindow)).Int("sharedkv", int64(cfg.SharedKVLayers)).Int("vocab", int64(cfg.VocabularySize))
	b.Float("eps", float64(cfg.RMSNormEPS)).Float("embscale", float64(cfg.EmbeddingScale)).Float("attncap", float64(cfg.AttnSoftcapping))
	b.Str("wquant", mr.quantization).Str("kv", kvq).Str("platform", mr.Platform.String())
	b.Int("hadamard", boolInt(mr.hadamard != nil)).Int("ple", int64(mr.pleDim))
	if slices.Contains(cfg.LayerIsLinearAttn, true) {
		b.Str("rope-pairs", "leading") // KV of hybrid models stored before they rotated with the leading pairs (gprogram.RO_PE_LEADING) is wrong
	}
	if cfg.NemoChonk != nil {
		b.Str("nemochonk", fmt.Sprint(*cfg.NemoChonk)).Str("sparse-index", fmt.Sprint(cfg.SparseHeads, cfg.SparseKeyDim, cfg.SparseTopK))
	}
	return b.Sum()
}

func boolInt(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

// chunkGeometry converts the pool layout of this call into the chunk store view.
func (mr *ModelRunner) chunkGeometry(spec kvlayout.Spec, slots int, kvq string, perSeqBytes int64) *chunkstore.Geometry {
	key := chunkGeomKey{slots, kvq}
	if g, ok := mr.chunk.geoms[key]; ok && g.RegionBytes == perSeqBytes {
		return g
	}
	spec.Slots = slots
	l := kvlayout.Build(spec)
	g := &chunkstore.Geometry{Quant: kvq, Slots: slots, RegionBytes: perSeqBytes}
	for j := 0; j < spec.NumLayers; j++ {
		lg := chunkstore.LayerGeom{}
		shared := j < len(mr.layouts) && mr.layouts[j].RefKVLayer >= 0 && mr.layouts[j].RefKVLayer != j
		if l.Has(j) && !shared {
			heads, dim := spec.NumKVHeads, spec.HeadDim
			if spec.KVHeadsFor != nil {
				heads = spec.KVHeadsFor(j)
			}
			if spec.HeadDimFor != nil {
				dim = spec.HeadDimFor(j)
			}
			// What the kernels address is the per-layer shape the graph builder reads from the
			// layer layout (Gemma-4: sliding layers 256 wide although the pool is sized for the
			// widest), not the shape the pool was budgeted with: the two differ, and only the
			// kernels' addressing says where a position lives.
			if j < len(mr.layouts) {
				if d := mr.layouts[j].HeadDim; d > 0 {
					dim = d
				}
				if h := mr.layouts[j].NumKVHeads; h > 0 {
					heads = h
				}
			}
			lg = chunkstore.LayerGeom{Has: true, Heads: heads, HeadDim: dim, Stride: l.SlotsOf[j], KOff: l.KOffset(j), VOff: l.VOffset(j)}
			if l.RingOf(j) > 0 {
				lg.Ring = true
				if spec.WindowFor != nil {
					lg.Window = spec.WindowFor(j)
				}
			}
		}
		g.Layers = append(g.Layers, lg)
	}
	mr.chunk.geoms[key] = g
	return g
}

// chunkPerfPriors are the priors of the load-vs-recompute rule at runner load, so the free-chunk decision is the same on every run until
// measurements (store loads, runner prefills) refine them. Explicit options win. Host->device bandwidth is measured on the driver with one
// timed copy (a property of this machine, not a constant); the prefill rate and the disk rate are platform class constants: a GPU class
// device (about 1e13 FLOP/s effective on quantized prefill), the CPU platform (about 2e11), and an NVMe-class disk (2 GB/s).
func (mr *ModelRunner) chunkPerfPriors(o RunnerOptions) (gpuFlops, diskBps, hostBps float64) {
	gpuFlops, diskBps, hostBps = o.ChunkStoreGPUFlops, o.ChunkStoreDiskBps, o.ChunkStoreHostBps
	if gpuFlops <= 0 {
		gpuFlops = 1e13
		p := mr.Platform
		if p == gpuer.PLATFORM_AUTO {
			p = gpuer.DetectPlatform()
		}
		if p == gpuer.PLATFORM_CPU {
			gpuFlops = 2e11
		}
	}
	if diskBps <= 0 {
		diskBps = 2e9
	}
	if hostBps <= 0 {
		hostBps = 1e9 // used only if the timed copy below fails
		const n = 16 << 20
		if drv := mr.Gpuer.Driver; drv != nil {
			if buf, err := drv.Alloc(n); err == nil {
				host := make([]byte, n)
				_ = drv.MemcpyH2D(buf, host) // warm-up
				t0 := time.Now()
				if err := drv.MemcpyH2D(buf, host); err == nil {
					_ = drv.SynchronizeDevice()
					if d := time.Since(t0); d > 0 {
						hostBps = float64(n) / d.Seconds()
					}
				}
				_ = drv.Free(buf)
			}
		}
	}
	return
}
