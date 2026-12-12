package llm

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// writeMultiLayerLlamaGGUF is writeValidLlamaGGUF (engineLoad_test.go)
// generalized to numLayers transformer blocks with bigger dims, so
// Promote/Evict/ClaimArena/ReleaseArena (which only matter once a model
// has more than one layer to grow/shrink across, and GPULimitMB has real
// MB-scale headroom to bite on) have something real to exercise. ~15MB
// per layer at these dims (512 embedding, 2048 ffn) -- big enough that a
// GPULimitMB of a few tens of MB gives a clean 1-layer floor under a
// several-layer model, small enough this still loads in well under a
// second on the CPU backend.
func writeMultiLayerLlamaGGUF(t *testing.T, numLayers int) string {
	return writeMultiLayerLlamaGGUFSeeded(t, numLayers, 0)
}

// writeMultiLayerLlamaGGUFSeeded is writeMultiLayerLlamaGGUF with random weights
// (seed != 0): the all-zero model makes every layer a no-op, which cannot tell a
// correct KV cache from a wrong one. Token embeddings and the output head are
// random too, so different tokens and positions give different logits.
func writeMultiLayerLlamaGGUFSeeded(t *testing.T, numLayers int, seed int64) string {
	t.Helper()

	const embDim = 512
	const ffnDim = 2048
	const kvDim = embDim / 2 // head_count_kv=2, head_count=4

	meta := map[string]any{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(512),
		"llama.embedding_length":        uint32(embDim),
		"llama.block_count":             uint32(numLayers),
		"llama.attention.head_count":    uint32(4),
		"llama.attention.head_count_kv": uint32(2),
		"llama.feed_forward_length":     uint32(ffnDim),
		"tokenizer.ggml.tokens":         []string{"<unk>", "<s>", "</s>", "[PAD]", "<|im_start|>", "<turn|>", "hello", "world"},
		"tokenizer.ggml.scores":         []float32{0, 0, 0, 0, 0, 0, 0, 0},
		"text.ggml.model":               "llama",
		"general.alignment":             uint64(32),
	}

	rng := rand.New(rand.NewSource(seed + 1))
	weights := func(n int) []byte {
		b := make([]byte, n*4)
		if seed != 0 {
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(float32(rng.NormFloat64()*0.05)))
			}
		}
		return b
	}
	tokenEmbdData := make([]byte, embDim*8*4)
	for tok := 0; tok < 8; tok++ {
		for i := 0; i < embDim; i++ {
			binary.LittleEndian.PutUint32(tokenEmbdData[(tok*embDim+i)*4:], math.Float32bits(1.0))
		}
	}
	normData := make([]byte, embDim*4)
	for i := 0; i < embDim; i++ {
		binary.LittleEndian.PutUint32(normData[i*4:], math.Float32bits(1.0))
	}
	outputWeightData := make([]byte, embDim*8*4)
	for i := 0; i < embDim; i++ {
		binary.LittleEndian.PutUint32(outputWeightData[(6*embDim+i)*4:], math.Float32bits(2.0))
	}
	if seed != 0 {
		tokenEmbdData = weights(embDim * 8)
		outputWeightData = weights(embDim * 8)
	}

	type tensor = struct {
		Name string
		Dims []uint64
		Type uint32
		Data []byte
	}
	tensors := []tensor{
		{"token_embd.weight", []uint64{embDim, 8}, 0, tokenEmbdData},
		{"output_norm.weight", []uint64{embDim}, 0, normData},
		{"output.weight", []uint64{embDim, 8}, 0, outputWeightData},
	}
	for l := 0; l < numLayers; l++ {
		prefix := fmt.Sprintf("blk.%d.", l)
		tensors = append(tensors,
			tensor{prefix + "attn_norm.weight", []uint64{embDim}, 0, normData},
			tensor{prefix + "attn_q.weight", []uint64{embDim, embDim}, 0, weights(embDim * embDim)},
			tensor{prefix + "attn_k.weight", []uint64{embDim, kvDim}, 0, weights(embDim * kvDim)},
			tensor{prefix + "attn_v.weight", []uint64{embDim, kvDim}, 0, weights(embDim * kvDim)},
			tensor{prefix + "attn_output.weight", []uint64{embDim, embDim}, 0, weights(embDim * embDim)},
			tensor{prefix + "ffn_norm.weight", []uint64{embDim}, 0, normData},
			tensor{prefix + "ffn_gate.weight", []uint64{embDim, ffnDim}, 0, weights(embDim * ffnDim)},
			tensor{prefix + "ffn_up.weight", []uint64{embDim, ffnDim}, 0, weights(embDim * ffnDim)},
			tensor{prefix + "ffn_down.weight", []uint64{ffnDim, embDim}, 0, weights(ffnDim * embDim)},
		)
	}

	rawBytes := createTestGGUF(t, meta, tensors)
	filePath := filepath.Join(t.TempDir(), "multilayer.gguf")
	require.NoError(t, os.WriteFile(filePath, rawBytes, 0644))
	return filePath
}

// loadMultiLayer loads path with opts and registers mr.Close() as cleanup,
// so the file's mmap is released before t.TempDir()'s own cleanup tries
// to remove it (an unreleased mmap makes that delete fail on Windows).
func loadMultiLayer(t *testing.T, path string, opts RunnerOptions) *ModelRunner {
	t.Helper()
	mr, err := NewModelRunner(path, opts)
	require.NoError(t, err)
	t.Cleanup(func() { _ = mr.Close() })
	return mr
}

// perLayerBytesFor loads a fully-resident copy of the same checkpoint just
// to read off a real per-layer byte size, so floor-sizing math in these
// tests tracks whatever createTestGGUF/computeLayerLayout actually
// produce rather than a guessed constant that could silently drift.
func perLayerBytesFor(t *testing.T, path string) int64 {
	t.Helper()
	mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU})
	require.NotEmpty(t, mr.layouts)
	sz := mr.layouts[0].TotalBytes
	require.Positive(t, sz)
	return sz
}

// boundedModel loads an 8 layer checkpoint whose GPU limit leaves a floor of a
// few layers, with an arena of its own so nothing promotes in the background.
func boundedModel(t *testing.T, numLayers int, arena *SharedWeightArena) (mr *ModelRunner, perLayer int64) {
	t.Helper()
	path := writeMultiLayerLlamaGGUF(t, numLayers)
	perLayer = perLayerBytesFor(t, path)
	limitMB := int((perLayer*11/2+(1<<20))>>20) + 1
	mr = loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB, Arena: arena})
	require.Less(t, mr.MinResidentLayers(), numLayers, "the fixture must leave cold layers")
	return mr, perLayer
}

func Test_stitchFloorAndBeyondChunks(t *testing.T) {
	t.Run("cuts the plan at the floor and continues the chunk numbering", func(t *testing.T) {
		chunkOf, offIn, logical, sizes, bases, floorChunks := stitchFloorAndBeyondChunks([]int64{10, 10, 10, 10}, 2, 100, 15)
		assert.Equal(t, 1, floorChunks)
		assert.Equal(t, []int{0, 0, 1, 2}, chunkOf)
		assert.Equal(t, []int64{0, 10, 0, 0}, offIn)
		assert.Equal(t, []uint64{0, 10, 20, 30}, logical)
		assert.Equal(t, []int64{20, 10, 10}, sizes)
		assert.Equal(t, []uint64{0, 20, 30}, bases)
	})
	t.Run("a floor that covers every layer adds no spurious trailing chunk", func(t *testing.T) {
		chunkOf, _, _, sizes, bases, floorChunks := stitchFloorAndBeyondChunks([]int64{10, 10, 10}, 3, 100, 100)
		assert.Equal(t, 1, floorChunks)
		assert.Equal(t, []int{0, 0, 0}, chunkOf)
		assert.Equal(t, []int64{30}, sizes)
		assert.Equal(t, []uint64{0}, bases)
	})
	t.Run("a floor past the layer count is clamped", func(t *testing.T) {
		chunkOf, _, _, sizes, _, floorChunks := stitchFloorAndBeyondChunks([]int64{10, 10}, 9, 100, 100)
		assert.Equal(t, 1, floorChunks)
		assert.Equal(t, []int{0, 0}, chunkOf)
		assert.Equal(t, []int64{20}, sizes)
	})
	t.Run("a negative floor means everything is beyond it", func(t *testing.T) {
		chunkOf, _, logical, _, _, floorChunks := stitchFloorAndBeyondChunks([]int64{10, 10}, -3, 100, 100)
		assert.Equal(t, []uint64{0, 10}, logical)
		assert.Equal(t, floorChunks, chunkOf[0])
	})
	t.Run("the layers of the floor stay in the floor chunks", func(t *testing.T) {
		chunkOf, _, _, _, _, floorChunks := stitchFloorAndBeyondChunks([]int64{40, 40, 40, 40}, 2, 50, 200)
		assert.Equal(t, 2, floorChunks, "40+40 does not fit the 50 byte limit")
		assert.Equal(t, []int{0, 1, 2, 2}, chunkOf)
	})
	t.Run("no layers at all", func(t *testing.T) {
		chunkOf, _, _, _, _, _ := stitchFloorAndBeyondChunks(nil, 0, 100, 100)
		assert.Empty(t, chunkOf)
	})
}

func TestModelRunner_ReleaseArena(t *testing.T) {
	t.Run("a runner without an arena does nothing", func(t *testing.T) {
		mr := loadMultiLayer(t, writeMultiLayerLlamaGGUF(t, 2), RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		assert.NotPanics(t, mr.ReleaseArena)
	})
	t.Run("gives up the ownership but keeps the buffer", func(t *testing.T) {
		arena := NewSharedWeightArena()
		mr, _ := boundedModel(t, 6, arena)
		require.NoError(t, mr.ClaimArena(context.Background()))
		require.Same(t, mr, arena.owner)
		mr.ReleaseArena()
		assert.Nil(t, arena.owner)
		assert.Greater(t, arena.Size(), int64(0))
	})
	t.Run("a runner that does not own the arena leaves the owner alone", func(t *testing.T) {
		arena := NewSharedWeightArena()
		owner, _ := boundedModel(t, 6, arena)
		other, _ := boundedModel(t, 6, arena)
		require.NoError(t, owner.ClaimArena(context.Background()))
		other.ReleaseArena()
		assert.Same(t, owner, arena.owner)
	})
}

func TestModelRunner_Evict(t *testing.T) {
	t.Run("a target below the floor is clamped to it", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		floor := mr.MinResidentLayers()
		<-mr.Promote(ctx)
		require.Equal(t, 6, mr.ResidencePlan().NumResident)
		<-mr.Evict(ctx, -5)
		assert.Equal(t, floor, mr.ResidencePlan().NumResident)
	})
	t.Run("stops at a target in between", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		<-mr.Promote(ctx)
		<-mr.Evict(ctx, 5)
		assert.Equal(t, 5, mr.ResidencePlan().NumResident)
	})
	t.Run("already at the target does nothing", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		floor := mr.MinResidentLayers()
		<-mr.Evict(context.Background(), floor)
		assert.Equal(t, floor, mr.ResidencePlan().NumResident)
	})
	t.Run("a cancelled context ends the loop immediately", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		<-mr.Promote(ctx)
		cancel()
		<-mr.Evict(ctx, 0)
		assert.Equal(t, 6, mr.ResidencePlan().NumResident)
	})
	t.Run("a closed runner stops the loop", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		<-mr.Promote(ctx)
		require.NoError(t, mr.Close())
		<-mr.Evict(ctx, 0)
	})
}

func TestModelRunner_coldLayerBlobLocked(t *testing.T) {
	mr, _ := boundedModel(t, 6, NewSharedWeightArena())
	l := mr.MinResidentLayers()
	sz := mr.layouts[l].TotalBytes
	t.Run("a packed layer is returned as it is", func(t *testing.T) {
		saved := mr.packedLayers
		t.Cleanup(func() { mr.packedLayers = saved })
		mr.packedLayers = make([][]byte, len(mr.layouts))
		mr.packedLayers[l] = []byte{1, 2, 3}
		blob, err := mr.coldLayerBlobLocked(l, sz)
		require.NoError(t, err)
		assert.Equal(t, []byte{1, 2, 3}, blob)
	})
	t.Run("a streamable cold store is read layer by layer", func(t *testing.T) {
		// Only a disk offload keeps its cold layers in a streamable file.
		path := writeMultiLayerLlamaGGUF(t, 6)
		limitMB := int((perLayerBytesFor(t, path)*11/2+(1<<20))>>20) + 1
		disk := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB, OffloadStorage: core.OFFLOAD_DISK})
		require.True(t, disk.coldStore.Streamable(), "a disk offload keeps a streamable cold store")
		dl := disk.MinResidentLayers()
		require.Less(t, dl, 6, "the fixture must leave cold layers")
		disk.packedLayers = nil
		dsz := disk.layouts[dl].TotalBytes
		blob, err := disk.coldLayerBlobLocked(dl, dsz)
		require.NoError(t, err)
		assert.Len(t, blob, int(dsz))
	})
	t.Run("without any source the layer cannot be read", func(t *testing.T) {
		savedP, savedC := mr.packedLayers, mr.coldStore
		t.Cleanup(func() { mr.packedLayers, mr.coldStore = savedP, savedC })
		mr.packedLayers, mr.coldStore = nil, nil
		blob, err := mr.coldLayerBlobLocked(l, sz)
		require.Error(t, err)
		assert.ErrorContains(t, err, "no cold source")
		assert.Nil(t, blob)
	})
}

func TestModelRunner_ensureAllChunksAllocatedLocked(t *testing.T) {
	t.Run("allocates every missing chunk once, back to back", func(t *testing.T) {
		path := writeMultiLayerLlamaGGUF(t, 6)
		perLayer := perLayerBytesFor(t, path)
		limitMB := int((perLayer*11/2+(1<<20))>>20) + 1
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB})
		mr.residencyMu.Lock()
		defer mr.residencyMu.Unlock()
		before := len(mr.weightChunks.Buffers)
		require.NoError(t, mr.ensureAllChunksAllocatedLocked())
		assert.Equal(t, len(mr.chunkSizes), len(mr.weightChunks.Buffers))
		assert.GreaterOrEqual(t, len(mr.weightChunks.Buffers), before)
		after := len(mr.weightChunks.Buffers)
		require.NoError(t, mr.ensureAllChunksAllocatedLocked())
		assert.Equal(t, after, len(mr.weightChunks.Buffers), "a second call finds nothing missing")
	})
	t.Run("an allocation failure names the chunk", func(t *testing.T) {
		path := writeMultiLayerLlamaGGUF(t, 6)
		perLayer := perLayerBytesFor(t, path)
		limitMB := int((perLayer*11/2+(1<<20))>>20) + 1
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB})
		mr.residencyMu.Lock()
		defer mr.residencyMu.Unlock()
		if len(mr.weightChunks.Buffers) >= len(mr.chunkSizes) {
			t.Skip("every chunk is allocated at load")
		}
		real := mr.Gpuer
		mr.Gpuer = gpuer.NewFromDriver(failingDriver{GPUDriver: real.Driver, failAlloc: true}, real.Engine, nil)
		defer func() { mr.Gpuer = real }()
		err := mr.ensureAllChunksAllocatedLocked()
		require.Error(t, err)
		assert.ErrorContains(t, err, "alloc chunk")
	})
	t.Run("with an arena the chunks beyond the floor are views of it", func(t *testing.T) {
		arena := NewSharedWeightArena()
		mr, _ := boundedModel(t, 6, arena)
		mr.residencyMu.Lock()
		defer mr.residencyMu.Unlock()
		require.NoError(t, mr.ensureAllChunksAllocatedLocked())
		assert.Same(t, mr, arena.owner)
		assert.Greater(t, arena.Size(), int64(0))
	})
}

func TestModelRunner_ensureArenaChunksAllocatedLocked(t *testing.T) {
	t.Run("claims the arena for the beyond-floor weights", func(t *testing.T) {
		arena := NewSharedWeightArena()
		mr, _ := boundedModel(t, 6, arena)
		mr.residencyMu.Lock()
		defer mr.residencyMu.Unlock()
		require.NoError(t, mr.ensureArenaChunksAllocatedLocked())
		var need int64
		for c := mr.floorChunkCount; c < len(mr.chunkSizes); c++ {
			need += mr.chunkSizes[c]
		}
		assert.Equal(t, need, arena.Size())
		assert.Equal(t, len(mr.chunkSizes), len(mr.weightChunks.Buffers))
	})
	t.Run("a model whose floor covers everything needs nothing", func(t *testing.T) {
		arena := NewSharedWeightArena()
		mr := loadMultiLayer(t, writeMultiLayerLlamaGGUF(t, 2), RunnerOptions{Platform: gpuer.PLATFORM_CPU, Arena: arena})
		mr.residencyMu.Lock()
		defer mr.residencyMu.Unlock()
		assert.NoError(t, mr.ensureArenaChunksAllocatedLocked())
		assert.Zero(t, arena.Size())
	})
	t.Run("an arena owned by another model is an error", func(t *testing.T) {
		arena := NewSharedWeightArena()
		first, _ := boundedModel(t, 6, arena)
		second, _ := boundedModel(t, 6, arena)
		require.NoError(t, first.ClaimArena(context.Background()))
		second.residencyMu.Lock()
		defer second.residencyMu.Unlock()
		err := second.ensureArenaChunksAllocatedLocked()
		require.Error(t, err)
		assert.ErrorContains(t, err, "claim arena")
	})
}

func Test_beyondFloorChunkBytes(t *testing.T) {
	t.Run("without an arena the hardware limit is used", func(t *testing.T) {
		assert.Equal(t, int64(4<<30), beyondFloorChunkBytes(false, 4<<30))
	})
	t.Run("an arena backs smaller chunks", func(t *testing.T) {
		assert.Equal(t, ARENA_CHUNK_BYTES, beyondFloorChunkBytes(true, 4<<30))
	})
	t.Run("never above the hardware limit", func(t *testing.T) {
		assert.Equal(t, int64(100<<20), beyondFloorChunkBytes(true, 100<<20))
		assert.Equal(t, ARENA_CHUNK_BYTES, beyondFloorChunkBytes(true, ARENA_CHUNK_BYTES+1))
	})
	t.Run("a test can shrink the arena chunk", func(t *testing.T) {
		old := arenaChunkBytes
		arenaChunkBytes = 1 << 20
		t.Cleanup(func() { arenaChunkBytes = old })
		assert.Equal(t, int64(1<<20), beyondFloorChunkBytes(true, 4<<30))
	})
}

func Test_promoteStageWorkers(t *testing.T) {
	n := promoteStageWorkers()
	assert.GreaterOrEqual(t, n, 2)
	assert.LessOrEqual(t, n, 8)
	assert.Equal(t, max(2, min(8, runtime.NumCPU()/2)), n)
}

func TestModelRunner_PromoteLayer(t *testing.T) {
	const numLayers = 8
	path := writeMultiLayerLlamaGGUF(t, numLayers)
	perLayer := perLayerBytesFor(t, path)

	// Comfortable room for 1 layer plus fixed/stream-slot overhead, but
	// well short of all numLayers -- forces a real floor below full
	// residency for this test to mean anything.
	limitBytes := perLayer*11/2 + (1 << 20)
	limitMB := int(limitBytes>>20) + 1
	// An Arena, even one only this test ever claims, disables
	// NewModelRunner' automatic background Promote() (see
	// engineLoad.go's tail -- it only fires when Arena == nil, precisely
	// so it never fights coder's own explicit, sequenced evict-then-
	// promote via an Arena). This test wants deterministic, manual
	// control over exactly when promotion happens, so it opts out the
	// same way.
	mr := loadMultiLayer(t, path, RunnerOptions{
		Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB, Arena: NewSharedWeightArena(),
	})

	floor := mr.MinResidentLayers() // stable at load; NumResident is not, see above
	require.GreaterOrEqual(t, floor, 3)
	require.Less(t, floor, numLayers, "fixture should force a real floor below full residency for this test to mean anything")
	require.Equal(t, floor, mr.ResidencePlan().NumResident, "no Arena claim yet -- should still be exactly at the floor")

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	<-mr.Promote(ctx)
	require.Equal(t, numLayers, mr.ResidencePlan().NumResident, "Promote should grow residency to every layer")

	<-mr.Evict(ctx, 0)
	require.Equal(t, floor, mr.ResidencePlan().NumResident, "Evict(0) should shrink back to the load-time floor, never below it")

	// PromoteLayer/EvictLayer one at a time, directly, for finer-grained
	// coverage of the boundary transition Promote/Evict's loops rely on.
	require.NoError(t, mr.PromoteLayer(ctx))
	require.Equal(t, floor+1, mr.ResidencePlan().NumResident)
	require.NoError(t, mr.EvictLayer(ctx))
	require.Equal(t, floor, mr.ResidencePlan().NumResident)

	// A model bigger than the shared arena is promoted only as far as the arena
	// reaches: Promote stops quietly (ErrArenaFull, not an error to the caller),
	// the layers promoted so far stay resident, and Evict still returns to the
	// floor. This is what keeps an oversized model (Qwen next to Bonsai) from
	// pushing the card into paged memory.
	t.Run("stops at the arena cap", func(t *testing.T) {
		const numLayers = 8
		path := writeMultiLayerLlamaGGUF(t, numLayers)
		perLayer := perLayerBytesFor(t, path)
		limitMB := int((perLayer*11/2+(1<<20))>>20) + 1

		// One layer per beyond-floor chunk, so the cap below bites at a layer boundary.
		old := arenaChunkBytes
		arenaChunkBytes = perLayer
		t.Cleanup(func() { arenaChunkBytes = old })

		arena := NewSharedWeightArena()
		mr := loadMultiLayer(t, path, RunnerOptions{
			Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB, Arena: arena,
		})
		floor := mr.MinResidentLayers()
		require.Less(t, floor, numLayers)

		// Room for exactly two beyond-floor layers' worth of weights, plus slack
		// smaller than one more layer.
		arena.SetMaxBytes(2*perLayer + perLayer/2)

		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		require.NoError(t, mr.ClaimArena(ctx), "a capped arena is still a successful claim")
		<-mr.Promote(ctx)

		got := mr.ResidencePlan().NumResident
		require.Greater(t, got, floor, "some layers beyond the floor must have been promoted")
		require.Less(t, got, numLayers, "the arena cannot hold every layer, so promotion must stop short")
		require.Less(t, arena.Size(), int64(numLayers-floor)*perLayer, "arena must not have grown to the model's full beyond-floor size")

		require.ErrorIs(t, mr.PromoteLayer(ctx), ErrArenaFull)
		require.Equal(t, got, mr.ResidencePlan().NumResident, "a refused promotion must not change residency")

		<-mr.Evict(ctx, 0)
		require.Equal(t, floor, mr.ResidencePlan().NumResident)
	})

	t.Run("errors for a cancelled context and a closed runner", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		assert.ErrorIs(t, mr.PromoteLayer(cancelled), context.Canceled)
		assert.NoError(t, mr.Close())
		assert.ErrorIs(t, mr.PromoteLayer(context.Background()), ErrRunnerClosed)
	})

	t.Run("uploads the layer and makes it resident", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		floor := mr.MinResidentLayers()
		require.NoError(t, mr.PromoteLayer(context.Background()))
		assert.Equal(t, floor+1, mr.ResidencePlan().NumResident)
		assert.NotNil(t, mr.residentLayers[floor], "the promoted layer has a device view")
		assert.NotZero(t, mr.layerLogicalOffset[floor]+uint64(mr.offsetInChunk[floor])+1)
	})
}

func TestModelRunner_Promote(t *testing.T) {
	const numLayers = 8
	path := writeMultiLayerLlamaGGUF(t, numLayers)

	// GPULimitMB left at its zero value (unlimited) -- a single model with
	// no one to share VRAM with should load directly to full residency,
	// no Promote() call needed. This is the edge case
	// stitchFloorAndBeyondChunks's floorLayers==n guard exists for: the
	// "beyond floor" split must not add a spurious chunk when there's
	// nothing beyond the floor.
	mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU})

	require.Equal(t, numLayers, mr.ResidencePlan().NumResident, "unbounded GPULimitMB should give full residency immediately at load")
	require.Equal(t, numLayers, mr.MinResidentLayers())

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	<-mr.Promote(ctx) // no-op: already fully resident
	require.Equal(t, numLayers, mr.ResidencePlan().NumResident)
	<-mr.Evict(ctx, 0) // no-op: floor == every layer
	require.Equal(t, numLayers, mr.ResidencePlan().NumResident)

	// Closing a runner while its promotion is still running must neither panic nor
	// leave the climb writing into freed buffers (a model switch did exactly that:
	// the old model's Promote indexed weight chunks Close had just emptied).
	t.Run("close while promoting is safe", func(t *testing.T) {
		const numLayers = 24
		path := writeMultiLayerLlamaGGUF(t, numLayers)
		perLayer := perLayerBytesFor(t, path)
		limitMB := int((perLayer*11/2+(1<<20))>>20) + 1

		for i := 0; i < 20; i++ {
			arena := NewSharedWeightArena()
			mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB, Arena: arena})
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			require.NoError(t, mr.ClaimArena(ctx))
			done := mr.Promote(ctx)
			time.Sleep(time.Duration(i%4) * time.Millisecond)
			require.NoError(t, mr.Close())
			<-done // the climb ends instead of crashing
			cancel()

			require.ErrorIs(t, mr.PromoteLayer(context.Background()), ErrRunnerClosed)
			require.ErrorIs(t, mr.ClaimArena(context.Background()), ErrRunnerClosed)
		}
	})

	t.Run("stops on a cancelled context or a closed runner", func(t *testing.T) {
		t.Run("a cancelled context promotes nothing", func(t *testing.T) {
			mr, _ := boundedModel(t, 6, NewSharedWeightArena())
			floor := mr.MinResidentLayers()
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			<-mr.Promote(ctx)
			assert.Equal(t, floor, mr.ResidencePlan().NumResident)
		})
		t.Run("a closed runner ends the climb quietly", func(t *testing.T) {
			mr, _ := boundedModel(t, 6, NewSharedWeightArena())
			require.NoError(t, mr.Close())
			<-mr.Promote(context.Background())
		})
	})
}

func TestModelRunner_ClaimArena(t *testing.T) {
	const numLayers = 8
	pathA := writeMultiLayerLlamaGGUF(t, numLayers)
	pathB := writeMultiLayerLlamaGGUF(t, numLayers)
	perLayer := perLayerBytesFor(t, pathA)
	limitBytes := perLayer*11/2 + (1 << 20)
	limitMB := int(limitBytes>>20) + 1

	arena := NewSharedWeightArena()
	mrA := loadMultiLayer(t, pathA, RunnerOptions{
		Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB, Arena: arena,
	})
	mrB := loadMultiLayer(t, pathB, RunnerOptions{
		Platform: gpuer.PLATFORM_CPU, GPULimitMB: limitMB, Arena: arena,
	})

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	require.NoError(t, mrA.ClaimArena(ctx))
	<-mrA.Promote(ctx)
	require.Equal(t, numLayers, mrA.ResidencePlan().NumResident)

	// B claiming while A still holds the arena must fail, not silently
	// proceed -- exactly one model may own it at a time.
	require.Error(t, mrB.ClaimArena(ctx))

	// A releases by evicting all the way back to its own floor.
	<-mrA.Evict(ctx, 0)
	require.Equal(t, mrA.MinResidentLayers(), mrA.ResidencePlan().NumResident)

	// Now B can claim and promote using the same (released) arena buffer.
	require.NoError(t, mrB.ClaimArena(ctx))
	<-mrB.Promote(ctx)
	require.Equal(t, numLayers, mrB.ResidencePlan().NumResident)

	t.Run("no arena means nothing to claim", func(t *testing.T) {
		mr := loadMultiLayer(t, writeMultiLayerLlamaGGUF(t, 2), RunnerOptions{Platform: gpuer.PLATFORM_CPU})
		assert.NoError(t, mr.ClaimArena(context.Background()), "a runner without an arena has nothing to claim")
	})

	t.Run("a cancelled context and a closed runner are refused", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		assert.ErrorIs(t, mr.ClaimArena(cancelled), context.Canceled)
		require.NoError(t, mr.Close())
		assert.ErrorIs(t, mr.ClaimArena(context.Background()), ErrRunnerClosed)
	})
}

// A parked model gives its KV pool back, and generating again afterwards
// re-creates it: ReleaseKV must not leave dangling device pointers in the
// graph cache.
func TestModelRunner_ReleaseKV(t *testing.T) {
	path := writeMultiLayerLlamaGGUF(t, 2)
	mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU})

	mr.ReleaseKV() // nothing allocated yet: must be a harmless no-op
	require.Nil(t, mr.kvPool.buf)

	gen := func() {
		_, err := mr.GenerateBatched(context.Background(), [][]int32{{1, 6, 7}}, text.SamplingConfig{Temperature: 0.0, TopP: 1.0}, 2, nil, nil, nil)
		require.NoError(t, err)
	}
	gen()
	require.NotNil(t, mr.kvPool.buf, "first generation allocates the KV pool")

	mr.ReleaseKV()
	require.Nil(t, mr.kvPool.buf, "ReleaseKV must free the KV pool")
	require.Zero(t, mr.kvPool.bytes)

	gen()
	require.NotNil(t, mr.kvPool.buf, "the next generation re-creates the pool")
}

func TestModelRunner_EvictLayer(t *testing.T) {
	t.Run("errors for a cancelled context and a closed runner", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		assert.ErrorIs(t, mr.EvictLayer(cancelled), context.Canceled)
		assert.NoError(t, mr.EvictLayer(context.Background()), "at the floor eviction is a no-op")
		assert.Equal(t, mr.MinResidentLayers(), mr.ResidencePlan().NumResident)
		assert.NoError(t, mr.Close())
		assert.ErrorIs(t, mr.EvictLayer(context.Background()), ErrRunnerClosed)
	})

	t.Run("a promoted layer is made cold again", func(t *testing.T) {
		mr, _ := boundedModel(t, 6, NewSharedWeightArena())
		ctx := context.Background()
		floor := mr.MinResidentLayers()
		require.NoError(t, mr.PromoteLayer(ctx))
		require.NoError(t, mr.EvictLayer(ctx))
		assert.Nil(t, mr.residentLayers[floor], "the evicted layer has no device view any more")
		assert.Zero(t, mr.layerLogicalOffset[floor], "a cold layer reads at offset zero of its staging slot")
		assert.Equal(t, floor, mr.ResidencePlan().NumResident)
	})
}

func Test_MaxResidentLayersCapsLoadAndPromotion(t *testing.T) {
	path := writeMultiLayerLlamaGGUF(t, 8)
	mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, MaxResidentLayers: 4})
	require.Equal(t, 4, mr.ResidencePlan().NumResident, "the first four layers are resident")
	require.True(t, mr.ResidencePlan().Streaming(8))
	// the standalone load starts a background climb to full residency; the cap ends it at once
	<-mr.Promote(context.Background())
	assert.Equal(t, 4, mr.ResidencePlan().NumResident, "promotion stops at the cap")
	assert.ErrorIs(t, mr.PromoteLayer(context.Background()), ErrArenaFull)
}
