package llm

import (
	"bytes"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
)

// expertSlabs copies the host-side unit slabs of every routed layer.
func expertSlabs(t *testing.T, s *expertStore) map[int][]byte {
	t.Helper()
	out := map[int][]byte{}
	for l := 0; l < s.layers; l++ {
		if !s.isMoE[l] || s.vram[l] {
			continue
		}
		var b []byte
		if s.hostBufs[l] != nil {
			b = s.hostBufs[l]
		} else {
			b = s.hostOnly[l].(interface{ Bytes() []byte }).Bytes()
		}
		out[l] = append([]byte(nil), b...)
	}
	return out
}

// TestFlintTinyExpertCacheRoundTrip: the first load repacks the checkpoint into the cache file, the second one reads
// the cache and must see byte-identical expert slabs and the same answers; a corrupted/incomplete cache is ignored.
func TestFlintTinyExpertCacheRoundTrip(t *testing.T) {
	path, model := writeTinyFlintGGUF(t, 5)
	prompts := tfPrompts()
	const newTokens = 8
	for _, plat := range tfSupportedPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) {
			dir := t.TempDir()
			setForTest(t, &expertCacheDir, func() string { return dir })
			setForTest(t, &expertCacheMinBytes, 0)
			load := func() *ModelRunner {
				return loadMultiLayer(t, path, RunnerOptions{Platform: plat, KVQuant: "fp32", KVBudgetBytes: 64 << 20})
			}
			mr1 := load()
			first := expertSlabs(t, mr1.experts)
			files, _ := filepath.Glob(filepath.Join(dir, "experts-*.bin"))
			require.Len(t, files, 1, "the first load writes the repacked cache")
			require.NoError(t, mr1.Close())

			mr2 := load()
			second := expertSlabs(t, mr2.experts)
			require.Equal(t, len(first), len(second))
			for l, b := range first {
				require.True(t, bytes.Equal(b, second[l]), "layer %d differs between checkpoint and cache load", l)
			}
			got := tfRun(t, mr2, prompts, newTokens)
			for i, p := range prompts {
				require.Equal(t, tfDecode(model.greedy(p, newTokens)), got[i])
			}
			require.NoError(t, mr2.Close())

			// flip the "complete" flag: the cache is ignored and rewritten
			f, err := os.OpenFile(files[0], os.O_RDWR, 0)
			require.NoError(t, err)
			_, err = f.WriteAt([]byte{0}, 32)
			require.NoError(t, err)
			require.NoError(t, f.Close())
			mr3 := load()
			for l, b := range first {
				require.True(t, bytes.Equal(b, expertSlabs(t, mr3.experts)[l]), "layer %d differs after the incomplete cache was rebuilt", l)
			}
			c := newExpertCacheFileForTest(t, mr3.experts, files[0])
			require.NoError(t, mr3.Close())
			require.True(t, c.valid(), "the rebuilt cache is complete again")
		})
	}
}

// newExpertCacheFileForTest rebuilds the descriptor of an existing cache file for validity checks.
func newExpertCacheFileForTest(t *testing.T, s *expertStore, path string) *expertCacheFile {
	var layers []int
	for l := 0; l < s.layers; l++ {
		if s.isMoE[l] {
			layers = append(layers, l)
		}
	}
	return &expertCacheFile{path: path, layers: layers, slotSize: int64(s.experts) * s.unitBytes, unit: s.unitBytes, experts: s.experts}
}

// TestFlintTinyRepeatedLoadNoPinnedGrowth: load -> close in a loop in ONE process; on ROCm the driver-owned pinned
// allocations must be recycled (the process's private bytes may not grow cycle over cycle).
func TestFlintTinyRepeatedLoadNoPinnedGrowth(t *testing.T) {
	// Pinned host memory and the VRAM tier it spills into are ROCm's; a unified-memory backend keeps every
	// routed layer in a plain driver allocation, so this assertion has nothing to describe there.
	if gpuer.DetectPlatform() != gpuer.PLATFORM_RO_CM {
		t.Skipf("pinned-memory behaviour is specific to ROCm; this host's GPU is %v", gpuer.DetectPlatform())
	}
	path, _ := writeTinyFlintGGUF(t, 5)
	var base uint64
	for cycle := 0; cycle < 6; cycle++ {
		mr, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_RO_CM, KVQuant: "fp32", KVBudgetBytes: 64 << 20})
		require.NoError(t, err)
		require.NoError(t, mr.Close())
		runtime.GC()
		if cycle == 1 {
			base = processPrivateBytes()
		}
		if cycle == 5 && base > 0 {
			grown := int64(processPrivateBytes()) - int64(base)
			t.Logf("private bytes grew by %d KB over 4 cycles", grown>>10)
			require.Less(t, grown, int64(64<<20), "load/close cycles must not leak")
		}
	}
}
