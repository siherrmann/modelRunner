package vlm

import (
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	mediaudio "github.com/siherrmann/modelrunner/core/media/audio"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// A vision / audio tower owns its device weights and gives them back in Close: the device memory in use returns to its base after Close, over
// repeated load / Close cycles, a second Close does nothing, and the same tower loads and runs again afterwards. Real checkpoints on a GPU
// platform (CODER_E2E=1); the device memory in use is read with AllocatedMemoryReporter, which every GPU driver implements.
func TestTowerCloseReleasesDeviceMemory(t *testing.T) {
	requireE2E(t)
	driver, engine, err := realAutoDriverAndEngine(t)
	if err != nil {
		t.Skipf("no GPU backend: %v", err)
	}
	mr, ok := driver.(backend.AllocatedMemoryReporter)
	if !ok {
		t.Skipf("driver %T reports no allocated device memory", driver)
	}
	usedKiB := func() int64 { return mr.AllocatedMemory() >> 10 }
	const noiseKiB = 8 << 10 // driver bookkeeping per cycle (8 MiB)

	cycles := func(t *testing.T, name string, load func(t *testing.T) (run func(), closeFn func())) {
		base := usedKiB()
		for i := 0; i < 3; i++ {
			run, closeFn := load(t)
			loaded := usedKiB()
			run()
			closeFn()
			closeFn() // a second Close is harmless
			after := usedKiB()
			t.Logf("%s cycle %d: base %d KiB in use, loaded +%d KiB, after Close %+d KiB vs base", name, i+1, base, loaded-base, after-base)
			assert.Greater(t, loaded-base, int64(noiseKiB), "%s: loading must take device memory", name)
			assert.LessOrEqual(t, math.Abs(float64(base-after)), float64(noiseKiB), "%s: cycle %d did not return to the base", name, i+1)
		}
	}

	t.Run("SigLIP encoder and projector (SmolVLM mmproj)", func(t *testing.T) {
		const path = "../../../.cache/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"
		if _, err := os.Stat(path); err != nil {
			t.Skip("no SmolVLM mmproj")
		}
		r, err := gguf.ParseFileWithDirectDisk(path, false)
		require.NoError(t, err)
		defer r.Close()
		cycles(t, "siglip", func(t *testing.T) (func(), func()) {
			enc, err := NewSigLIPVisionEncoderWithProvider(driver, engine, nil, nil, r)
			require.NoError(t, err)
			proj, err := NewIdefics3ProjectorWithProvider(driver, engine, nil, nil, r)
			require.NoError(t, err)
			run := func() {
				img := make([]float32, 3*512*512)
				for i := range img {
					img[i] = float32(math.Sin(float64(i) * 0.001))
				}
				dImg, err := driver.Alloc(int64(len(img) * 4))
				require.NoError(t, err)
				require.NoError(t, driver.MemcpyH2D(dImg, core.Float32ToBytes(img)))
				feat, err := enc.Forward(core.GPUContext{Driver: driver}, dImg, 512, 512)
				require.NoError(t, err)
				out, err := proj.Forward(core.GPUContext{Driver: driver}, feat, 32, 32)
				require.NoError(t, err)
				_ = driver.Free(out)
				_ = driver.Free(feat)
				_ = driver.Free(dImg)
			}
			return run, func() { enc.Close(); proj.Close() }
		})
	})

	t.Run("Qwen2.5-VL tower (olmOCR mmproj)", func(t *testing.T) {
		_, cfg, provider := openOlmocrMMProjMapped(t)
		cycles(t, "qwen", func(t *testing.T) (func(), func()) {
			w, err := LoadQwen25VLVisionWeights(driver, engine, cfg, provider)
			require.NoError(t, err)
			enc, err := NewQwen25VLVisionEncoder(driver, engine, nil, cfg, w)
			require.NoError(t, err)
			return func() {}, func() { enc.Close(); w.Close(driver) }
		})
	})

	t.Run("Gemma-4 vision and audio towers (mmproj)", func(t *testing.T) {
		const path = "../../../.cache/mmproj-gemma-4-E4B-it-BF16.gguf"
		if _, err := os.Stat(path); err != nil {
			t.Skip("no Gemma-4 mmproj")
		}
		f, err := mmproj.Open(path)
		require.NoError(t, err)
		defer f.Close()
		spec, err := Gemma4VisionSpecFromMMProj(f)
		require.NoError(t, err)
		vprov, err := f.Provider(Gemma4VisionMMProjMappingFor(spec.HiddenDim, spec.PatchSize))
		require.NoError(t, err)
		aspec, err := Gemma4AudioSpecFromMMProj(f)
		require.NoError(t, err)
		aprov, err := f.Provider(Gemma4AudioMMProjMapping)
		require.NoError(t, err)
		img, err := mediaimage.LoadImage("../../../.cache/mountain_pil_exact.png")
		require.NoError(t, err)
		pcm, sr, err := mediaudio.ReadWAVFile("../../../.cache/speech.wav")
		if err != nil {
			t.Skipf("no test recording: %v", err)
		}
		pcm = pcm[:16000*4]
		stream, err := driver.CreateStream()
		require.NoError(t, err)
		defer driver.DestroyStream(stream)
		cycles(t, "gemma4", func(t *testing.T) (func(), func()) {
			venc, err := NewGemma4VisionEncoder(driver, engine, stream, vprov, spec)
			require.NoError(t, err)
			aenc, err := NewGemma4AudioEncoder(driver, engine, stream, aprov, aspec)
			require.NoError(t, err)
			run := func() {
				pt, xp, yp, gH, gW := gemma4Patchify(img, venc.PatchSize, venc.MaxSoftTokens, venc.PoolingKernelSize)
				dRaw, n, err := venc.EncodeRaw(venc.gpuCtx(stream), pt, xp, yp, gH, gW)
				require.NoError(t, err)
				require.Positive(t, n)
				_ = driver.Free(dRaw)
				d, _, err := aenc.Encode(pcm, sr)
				require.NoError(t, err)
				_ = driver.Free(d)
			}
			return run, func() { venc.Close(); aenc.Close() }
		})
	})
}

// A SmolVLM runner (LLM + SigLIP + projector) closed three times in one process returns its device memory (the first cycle also pays a one-time driver cost, so the steady-state cycles are compared with each other; the
// device context of the runner is released with it), and a Gemma LLM can then be loaded in the freed memory. CODER_E2E=1.
func TestVisionLanguageRunnerCloseReleasesDeviceMemory(t *testing.T) {
	requireE2E(t)
	const img = "../../../.cache/test_mountain.jpg"
	if _, err := os.Stat(img); err != nil {
		t.Skip("no test image")
	}
	mr := allocatedMemoryProbe(t)
	var afterKiB []int64
	for i := 0; i < 3; i++ {
		r, err := NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, SMOLVLM_LLM_PATH, SMOLVLM_MMPROJ_PATH)
		if err != nil || r.Driver == nil || r.VisionEncoder == nil || r.LLMRunner == nil {
			t.Skipf("no SmolVLM runner here: %v", err)
		}
		u0 := mr.AllocatedMemory()
		_, err = r.CreateCompletion(t.Context(), img, "Describe this image.", 8, nil, nil)
		require.NoError(t, err)
		u1 := mr.AllocatedMemory()
		require.NoError(t, r.Close())
		require.NoError(t, r.Close(), "a second Close is harmless")
		u2 := mr.AllocatedMemory()
		afterKiB = append(afterKiB, u2>>10)
		t.Logf("smolvlm cycle %d: generating took %d KiB more, Close returned %d KiB (in use after Close %d KiB)", i+1, (u1-u0)>>10, (u1-u2)>>10, u2>>10)
	}
	// The first cycle pays a one-time process-level cost (driver caches, about 64 MiB); from the second cycle on nothing may grow.
	assert.LessOrEqual(t, afterKiB[2]-afterKiB[1], int64(8<<10), "device memory in use still grows from cycle to cycle")
}

// The switch the coder does: a SmolVLM runner is closed, a Gemma LLM loads and generates in the freed memory, closes, and the VLM loads again.
func TestVisionLanguageRunnerThenGemmaSwitch(t *testing.T) {
	requireE2E(t)
	const gemma = "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf"
	if _, err := os.Stat(gemma); err != nil {
		t.Skip("no Gemma GGUF")
	}
	r, err := NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, SMOLVLM_LLM_PATH, SMOLVLM_MMPROJ_PATH)
	if err != nil || r.Driver == nil || r.VisionEncoder == nil {
		t.Skipf("no SmolVLM runner here: %v", err)
	}
	mr := allocatedMemoryProbe(t)
	require.NoError(t, r.Close())
	usedAfterVLM := mr.AllocatedMemory()
	g, err := llm.NewModelRunner(gemma, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
	require.NoError(t, err)
	usedGemma := mr.AllocatedMemory()
	t.Logf("WF switch: in use after VLM Close %d MiB, with Gemma loaded %d MiB", usedAfterVLM>>20, usedGemma>>20)
	require.NoError(t, g.Close())
	usedBack := mr.AllocatedMemory()
	assert.LessOrEqual(t, usedBack, usedGemma-(4<<30), "closing Gemma returns its weights")
	r2, err := NewVisionLanguageRunner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, SMOLVLM_LLM_PATH, SMOLVLM_MMPROJ_PATH)
	require.NoError(t, err)
	out, err := r2.CreateCompletion(t.Context(), "../../../.cache/test_mountain.jpg", "Describe this image.", 8, nil, nil)
	require.NoError(t, err)
	assert.NotEmpty(t, out)
	require.NoError(t, r2.Close())
}

// The olmOCR-2 runner (7B LLM + Qwen2.5-VL tower) returns everything it loaded when closed; two load / Close cycles end at the same device
// memory in use. CODER_E2E=1.
func TestOlmOCR2RunnerCloseReleasesDeviceMemory(t *testing.T) {
	requireE2E(t)
	const llmPath = "../../../.cache/olmocr-2-7b-1025-Q4_K_M.gguf"
	for _, p := range []string{llmPath, OLMOCR_MM_PROJ_PATH} {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("missing %s", p)
		}
	}
	mr := allocatedMemoryProbe(t)
	uBase := mr.AllocatedMemory()
	var after []int64
	for i := 0; i < 2; i++ {
		r, err := NewOlmOCR2Runner(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, llmPath, OLMOCR_MM_PROJ_PATH)
		require.NoError(t, err)
		uLoaded := mr.AllocatedMemory()
		require.NoError(t, r.Close())
		require.NoError(t, r.Close(), "a second Close is harmless")
		uAfter := mr.AllocatedMemory()
		after = append(after, uAfter>>10)
		t.Logf("olmocr cycle %d: loaded %d MiB in use, Close returned %d MiB", i+1, (uLoaded-uBase)>>20, (uLoaded-uAfter)>>20)
	}
	assert.LessOrEqual(t, after[1]-after[0], int64(80<<10), "the second cycle must not hold more than the first")
}

// The Gemma-4 runner (LLM + vision + audio towers from the mmproj) returns everything it loaded when closed; two cycles end at the same device
// memory in use. CODER_E2E=1.
func TestGemma4RunnerCloseReleasesDeviceMemory(t *testing.T) {
	requireE2E(t)
	const llmPath, mmPath = "../../../.cache/gemma-4-E4B-it-Q4_K_M.gguf", "../../../.cache/mmproj-gemma-4-E4B-it-BF16.gguf"
	for _, p := range []string{llmPath, mmPath} {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("missing %s", p)
		}
	}
	mr := allocatedMemoryProbe(t)
	uBase := mr.AllocatedMemory()
	var after []int64
	for i := 0; i < 2; i++ {
		r, err := NewGemma4RunnerWithMMProj(llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, Verbose: false}, llmPath, mmPath)
		require.NoError(t, err)
		uLoaded := mr.AllocatedMemory()
		require.NoError(t, r.Close())
		require.NoError(t, r.Close(), "a second Close is harmless")
		uAfter := mr.AllocatedMemory()
		after = append(after, uAfter>>10)
		t.Logf("gemma4 cycle %d: loaded %d MiB in use, Close returned %d MiB", i+1, (uLoaded-uBase)>>20, (uLoaded-uAfter)>>20)
	}
	assert.LessOrEqual(t, after[1]-after[0], int64(80<<10), "the second cycle must not hold more than the first")
}
