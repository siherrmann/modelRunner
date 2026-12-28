package llm

import (
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

func TestStateLayoutOf(t *testing.T) {
	const batch = 3
	for name, write := range map[string]func(t *testing.T) string{
		"inkling 2": func(t *testing.T) string { path, _ := writeTinyInklingGGUF(t, 7); return path },
		"qwen 3.5":  func(t *testing.T) string { return llmtest.WriteTinyQwen35GGUF(t, 4, 7) },
		"qwen 4":    func(t *testing.T) string { path, _ := writeTinyQwen4GGUF(t, 7, q4Q41); return path },
		"nemochonk": func(t *testing.T) string { path, _ := writeTinyNemoChonkGGUF(t, 7, nil); return path },
	} {
		t.Run(name, func(t *testing.T) {
			mr := loadMultiLayer(t, write(t), RunnerOptions{Platform: gpuer.PLATFORM_CPU})
			require.True(t, mr.family().recurrent)
			s := stateLayoutOf(mr.Extractor.GetModelConfig(), mr.family(), batch)
			ends, names := map[bool]uint64{}, map[string]bool{}
			slices.SortFunc(s.sites, func(a, b stateSite) int { return int(a.off) - int(b.off) })
			for _, site := range s.sites {
				assert.Equal(t, ends[site.hist], site.off, "%s starts where the site in front of it ends", site.what)
				ends[site.hist] = site.off + batch*site.per
				want := s.stateRow
				if site.hist {
					want = s.histRow
				}
				assert.Equal(t, want, site.per, "%s has the stride of its pool", site.what)
				assert.False(t, names[site.what], "%s is there twice", site.what)
				names[site.what] = true
			}
			assert.NotEmpty(t, s.sites)
			assert.Equal(t, s.stateFloats, ends[false], "the state pool is full")
			assert.Equal(t, s.histFloats, ends[true], "the history pool is full")
		})
	}
}
