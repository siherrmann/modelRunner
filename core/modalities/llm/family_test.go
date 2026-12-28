package llm

import (
	"cmp"
	"context"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

func TestFamilyOf(t *testing.T) {
	hybrid := []bool{true, false}
	for _, c := range []struct {
		name string
		cfg  formats.ModelConfig
		ple  bool
		want stackKind
	}{
		{"llama", formats.ModelConfig{Architecture: "llama"}, false, STACK_LLAMA},
		{"qwen2vl", formats.ModelConfig{Architecture: "qwen2vl"}, false, STACK_LLAMA},
		{"gemma3", formats.ModelConfig{Architecture: "gemma3"}, false, STACK_LLAMA},
		{"gemma4 with per-layer embeddings", formats.ModelConfig{Architecture: "gemma4"}, true, STACK_GEMMA_4_E},
		{"gemma4 with experts", formats.ModelConfig{Architecture: "gemma4", ExpertCount: 8}, false, STACK_GEMMA_4_A},
		{"gemma4 with neither", formats.ModelConfig{Architecture: "gemma4"}, false, STACK_LLAMA},
		{"qwen35", formats.ModelConfig{Architecture: "qwen35", LayerIsLinearAttn: hybrid}, false, STACK_QWEN_35},
		{"qwen4", formats.ModelConfig{Architecture: "qwen4", Qwen4: &formats.Qwen4Config{}, LayerIsLinearAttn: hybrid}, false, STACK_QWEN_4},
		{"inkling2", formats.ModelConfig{Architecture: "inkling2", Inkling: &formats.InklingConfig{}, RoutedExperts: 16}, false, STACK_INKLING},
		{"nemochonk", formats.ModelConfig{Architecture: "nemochonk", NemoChonk: &formats.NemoChonk{}, LayerIsLinearAttn: hybrid}, false, STACK_NEMO_CHONK},
		{"flint", formats.ModelConfig{Architecture: "flint", RoutedExperts: 16}, false, STACK_FLINT},
		{"an unknown hybrid", formats.ModelConfig{Architecture: "qwen3next", LayerIsLinearAttn: hybrid}, false, STACK_NONE},
		{"an unknown name", formats.ModelConfig{Architecture: "mamba"}, false, STACK_NONE},
	} {
		t.Run(c.name, func(t *testing.T) { assert.Equal(t, c.want, familyOf(c.cfg, c.ple).stack) })
	}
	t.Run("properties follow the graph", func(t *testing.T) {
		q4 := familyOf(formats.ModelConfig{Architecture: "qwen4", Qwen4: &formats.Qwen4Config{}, LayerIsLinearAttn: hybrid}, false)
		assert.True(t, q4.recurrent && q4.routed && q4.rotations && q4.mrope)
		ink := familyOf(formats.ModelConfig{Architecture: "inkling2", Inkling: &formats.InklingConfig{}, RoutedExperts: 16}, false)
		assert.True(t, ink.recurrent && ink.routed && ink.adapters && !ink.mrope && !ink.rotations)
		chonk := familyOf(formats.ModelConfig{Architecture: "nemochonk", NemoChonk: &formats.NemoChonk{}, LayerIsLinearAttn: hybrid}, false)
		assert.True(t, chonk.recurrent && chonk.routed && !chonk.adapters && !chonk.mrope && !chonk.rotations)
		llama := familyOf(formats.ModelConfig{Architecture: "llama"}, false)
		assert.False(t, llama.recurrent || llama.routed || llama.rotations)
	})
}

func TestHasPerLayerEmbeddings(t *testing.T) {
	has := func(t *testing.T, path string) bool {
		mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVBudgetBytes: 64 << 20})
		return hasPerLayerEmbeddings(mr.Extractor, mr.Extractor.GetModelConfig())
	}
	t.Run("gemma 4", func(t *testing.T) { assert.True(t, has(t, writeTinyGemma4GGUF(t, 1))) })
	t.Run("a model without the table", func(t *testing.T) { assert.False(t, has(t, writeMultiLayerLlamaGGUFSeeded(t, 1, 7))) })
	t.Run("the n-gram table of qwen 4 is none", func(t *testing.T) {
		path, _ := writeTinyQwen4GGUF(t, 5, q4KM)
		assert.False(t, has(t, path))
	})
}

// familyToys are random-weight checkpoints of every family. A new architecture gets an entry here and thereby runs through every feature.
var familyToys = map[stackKind]func(t *testing.T) string{
	STACK_LLAMA:      func(t *testing.T) string { return writeMultiLayerLlamaGGUFSeeded(t, 8, 7) },
	STACK_GEMMA_4_E:  func(t *testing.T) string { return writeTinyGemma4GGUF(t, 3) },
	STACK_QWEN_35:    func(t *testing.T) string { return llmtest.WriteTinyQwen35GGUF(t, 12, 5) },
	STACK_QWEN_4:     func(t *testing.T) string { path, _ := writeTinyQwen4GGUF(t, 5, q4KM); return path },
	STACK_FLINT:      func(t *testing.T) string { path, _ := writeTinyFlintGGUF(t, 5); return path },
	STACK_INKLING:    func(t *testing.T) string { path, _ := writeTinyInklingGGUF(t, 5); return path },
	STACK_NEMO_CHONK: func(t *testing.T) string { path, _ := writeTinyNemoChonkGGUF(t, 5, nil); return path },
}

// TestModelRunner_family checks that every feature works with every family: it may change where the bytes are and how much is computed, never
// the answer of the same KV format.
func TestModelRunner_family(t *testing.T) {
	names := map[stackKind]string{STACK_LLAMA: "llama", STACK_GEMMA_4_E: "gemma4E", STACK_QWEN_35: "qwen35", STACK_QWEN_4: "qwen4", STACK_FLINT: "flint", STACK_INKLING: "inkling2", STACK_NEMO_CHONK: "nemochonk"}
	prompt := make([]int32, 45)
	for i := range prompt {
		prompt[i] = int32(3 + (i*i+i/3)%5)
	}
	longer := append(append([]int32{}, prompt...), 4, 6, 3, 7, 5)
	long := make([]int32, 300) // more than one chunk of the store
	for i := range long {
		long[i] = int32(3 + (i*i+i/3)%5)
	}
	for stack, write := range familyToys {
		for _, platform := range tfSupportedPlatforms(t) {
			t.Run(names[stack]+"/"+platform.String(), func(t *testing.T) {
				t.Parallel()
				path := write(t)
				resident := 5
				if stack == STACK_GEMMA_4_E {
					resident = 6 // the first global layer included: the planner wants room for three of the largest
				}
				if stack == STACK_NEMO_CHONK {
					resident = ncLayers - 3 // the toy is small
				}
				// ask answers the prompts one after the other, one runner for all
				ask := func(t *testing.T, o RunnerOptions, prompts ...[]int32) (answers []string, st BatchedStats, mr *ModelRunner) {
					o.Platform, o.KVBudgetBytes, o.ContextLength = platform, 64<<20, 512
					mr = loadMultiLayer(t, path, o)
					require.Equal(t, stack, mr.family().stack)
					require.Equal(t, o.KVQuant, cmp.Or(mr.kvQuantMode, "fp32"), "the runner uses the format under test")
					for _, p := range prompts {
						out, err := mr.GenerateBatched(context.Background(), [][]int32{p}, text.SamplingConfig{TopP: 1}, 10, nil, &st, nil)
						require.NoError(t, err)
						answers = append(answers, out[0])
					}
					return answers, st, mr
				}
				run := func(t *testing.T, o RunnerOptions) ([]string, BatchedStats, *ModelRunner) {
					return ask(t, o, prompt, longer)
				}
				for _, kv := range []string{"fp32", "q8_0", "q4_1"} {
					t.Run(kv, func(t *testing.T) {
						want, _, first := run(t, RunnerOptions{KVQuant: kv})
						has := first.family()
						require.NotEmpty(t, want[0])
						t.Run("streamed layers", func(t *testing.T) {
							got, _, mr := run(t, RunnerOptions{KVQuant: kv, MaxResidentLayers: resident})
							assert.True(t, mr.residencePlan.Streaming(int(mr.Extractor.GetModelConfig().BlockCount)))
							assert.Equal(t, want, got)
						})
						t.Run("prefix cache", func(t *testing.T) {
							got, st, _ := run(t, RunnerOptions{KVQuant: kv, KVCacheSeqs: 1})
							assert.Equal(t, want, got)
							assert.Positive(t, st.CachedTokens)
						})
						t.Run("kv cache in host memory", func(t *testing.T) {
							got, st, mr := run(t, RunnerOptions{KVQuant: kv, KVCacheSeqs: 1, KVOffload: core.KV_OFFLOAD_RAM})
							assert.Equal(t, want, got)
							assert.Positive(t, st.CachedTokens)
							assert.Zero(t, mr.KVPoolBytes(1), "it takes no device memory")
						})
						t.Run("attention measurement", func(t *testing.T) {
							measure := func(o RunnerOptions) []float32 {
								o.KVQuant = kv
								_, _, mr := ask(t, o)
								req := &AttnMassRequest{Cfg: backend.AttnMassConfig{NBlocks: 3, SegStart: []int{0, 100, 200, 280}, SegBucket: []int{0, 1, 2, 4}, QStart: 280, QEnd: 299, NLast: 4}, Detail: true}
								_, err := mr.MeasureAttnMass(context.Background(), long, req)
								require.NoError(t, err)
								return req.Result.Reduced[0]
							}
							want, got := measure(RunnerOptions{}), measure(RunnerOptions{MaxResidentLayers: resident})
							assert.Positive(t, want[0])
							assert.InDeltaSlice(t, want, got, 0.1) // of 200 and more in total; a quantized cache rounds
						})
						t.Run("hidden states after a layer", func(t *testing.T) {
							read := func(o RunnerOptions) []float32 {
								o.KVQuant = kv
								_, _, mr := ask(t, o)
								rows := &rowSink{at: map[int32][]float32{}}
								_, err := mr.GenerateBatched(context.Background(), [][]int32{prompt}, text.SamplingConfig{TopP: 1}, 1, nil, nil, &BatchedExtras{ImageTokenID: -1, PrefillSink: rows, TapLayers: 6})
								require.NoError(t, err)
								require.Len(t, rows.at, len(prompt)-1)
								return append(rows.at[3], rows.at[40]...)
							}
							want, got := read(RunnerOptions{}), read(RunnerOptions{MaxResidentLayers: resident})
							assert.NotZero(t, slices.Max(want))
							assert.InDeltaSlice(t, want, got, 0.01)
						})
						t.Run("images and three-axis positions", func(t *testing.T) {
							const pad, first, tiles = 2, 6, 12
							seen := append([]int32{}, prompt...)
							for i := range tiles {
								seen[first+i] = pad
							}
							// read gives the hidden states of the prompt's rows in front of, inside and behind the image
							read := func(mr *ModelRunner, vis RowVisual) (before, inside, behind []float32) {
								width := int(mr.Extractor.GetModelConfig().EmbeddingDim)
								r, flat := rand.New(rand.NewSource(11)), make([]float32, tiles*width)
								for i := range flat {
									flat[i] = float32(r.NormFloat64()) * 0.5
								}
								embeds, err := mr.Gpuer.Driver.Alloc(int64(len(flat)) * 4)
								require.NoError(t, err)
								defer mr.Gpuer.Driver.Free(embeds)
								require.NoError(t, mr.Gpuer.Driver.MemcpyH2D(embeds, sliceAsBytes(flat)))
								x := &BatchedExtras{ImageTokenID: -1}
								if vis.NumTokens > 0 {
									vis.Embeds, x.ImageTokenID = embeds, pad
								}
								if len(vis.MRoPETPos) > 0 {
									third := mr.layouts[len(mr.layouts)-1].RotaryDim / 6
									x.MRoPESections = [2]int{third, third}
								}
								rows := &rowSink{at: map[int32][]float32{}}
								x.RowVisual, x.PrefillSink = []RowVisual{vis}, rows
								_, err = mr.GenerateBatched(context.Background(), [][]int32{seen}, text.SamplingConfig{TopP: 1}, 1, nil, nil, x)
								require.NoError(t, err)
								return rows.at[first-1], rows.at[first+tiles-1], rows.at[40]
							}
							o := RunnerOptions{KVQuant: kv}
							_, _, mr := ask(t, o)
							o.MaxResidentLayers = resident
							_, _, streamed := ask(t, o)
							words, _, wordsBehind := read(mr, RowVisual{})
							before, inside, behind := read(mr, RowVisual{NumTokens: tiles})
							assert.InDeltaSlice(t, words, before, 1e-5, "what lies in front of an image does not see it")
							assert.Greater(t, distance(wordsBehind, behind), 1e-3, "what lies behind it does")
							b, i, a := read(streamed, RowVisual{NumTokens: tiles})
							assert.InDeltaSlice(t, slices.Concat(before, inside, behind), slices.Concat(b, i, a), 0.02, "streamed layers see it too")

							if !mr.family().mrope {
								return // refused, see TestFamily_supports
							}
							even, tiled := RowVisual{NumTokens: tiles}, RowVisual{NumTokens: tiles, MRoPEPositionDelta: 4 - tiles}
							for i := range int32(len(seen)) {
								even.MRoPETPos, even.MRoPEHPos, even.MRoPEWPos = append(even.MRoPETPos, i), append(even.MRoPEHPos, i), append(even.MRoPEWPos, i)
								p := [3]int32{i, i, i}
								if k := i - first; k >= tiles {
									p = [3]int32{i + 4 - tiles, i + 4 - tiles, i + 4 - tiles}
								} else if k >= 0 {
									p = [3]int32{first, first + k/4, first + k%4}
								}
								tiled.MRoPETPos, tiled.MRoPEHPos, tiled.MRoPEWPos = append(tiled.MRoPETPos, p[0]), append(tiled.MRoPEHPos, p[1]), append(tiled.MRoPEWPos, p[2])
							}
							_, i, a = read(mr, even)
							assert.InDeltaSlice(t, slices.Concat(inside, behind), slices.Concat(i, a), 0.01, "three equal axes are the plain positions")
							_, inside, behind = read(mr, tiled)
							assert.Greater(t, distance(i, inside), 1e-3)
							_, i, a = read(streamed, tiled)
							assert.InDeltaSlice(t, slices.Concat(inside, behind), slices.Concat(i, a), 0.02)
						})
						t.Run("adapters", func(t *testing.T) {
							if !has.adapters {
								return // refused, see TestFamily_supports
							}
							read := func(mr *ModelRunner) []float32 {
								rows := &rowSink{at: map[int32][]float32{}}
								_, err := mr.GenerateBatched(context.Background(), [][]int32{prompt}, text.SamplingConfig{TopP: 1}, 1, nil, nil, &BatchedExtras{ImageTokenID: -1, PrefillSink: rows})
								require.NoError(t, err)
								return append(rows.at[3], rows.at[40]...)
							}
							o := RunnerOptions{KVQuant: kv, LoRARank: 4}
							got, _, mr := run(t, o)
							assert.Equal(t, want, got, "an empty adapter changes nothing")
							plain := read(mr)
							roles := map[string]bool{}
							for _, l := range mr.layouts {
								for role := range l.LoRA {
									roles[role] = true
								}
							}
							require.NotEmpty(t, roles)
							for role := range roles {
								require.NoError(t, mr.SetAdapter(randomAdapter(mr, role), role))
								assert.Greater(t, distance(plain, read(mr)), 1e-3, "%s has a slot, so it needs a branch", role)
							}
							require.NoError(t, mr.SetAdapter(randomAdapter(mr, ""), "all"))
							adapted := read(mr)
							require.NoError(t, mr.ClearAdapter())
							assert.InDeltaSlice(t, plain, read(mr), 1e-6)
							o.MaxResidentLayers = resident
							_, _, mr = ask(t, o)
							require.NoError(t, mr.SetAdapter(randomAdapter(mr, ""), "all"))
							assert.InDeltaSlice(t, adapted, read(mr), 0.02, "streamed layers carry it too")
						})
						for _, place := range []core.KVOffload{core.KV_OFFLOAD_NONE, core.KV_OFFLOAD_RAM} {
							t.Run("parked and restored, kv cache in "+place.String(), func(t *testing.T) {
								o := RunnerOptions{KVQuant: kv, KVCacheSeqs: 1, KVOffload: place}
								_, _, mr := ask(t, o, prompt)
								parked, err := mr.ParkKV()
								require.NoError(t, err)
								require.NoError(t, mr.Close())
								o.ParkedKV = parked
								got, st, _ := ask(t, o, longer)
								assert.Equal(t, want[1:], got)
								assert.Positive(t, st.CachedTokens)
							})
						}
						t.Run("chunk store", func(t *testing.T) {
							o := RunnerOptions{KVQuant: kv, ChunkStoreDir: t.TempDir(), ChunkStoreGPUFlops: 1} // a device so slow that loading always pays
							want, _, mr := ask(t, o, long)
							assert.Positive(t, mr.LastChunkReuse().PersistedTokens)
							require.NoError(t, mr.Close())
							got, _, mr := ask(t, o, long)
							reuse := mr.LastChunkReuse()
							assert.Empty(t, reuse.Refused)
							assert.NoError(t, reuse.Err)
							assert.Equal(t, 256, reuse.TokensLoaded, "a new runner finds the prompt on disk")
							assert.Equal(t, want, got)
							require.NoError(t, mr.Close()) // the store keeps its files open
						})
					})
				}
			})
		}
	}
}

// distance is the largest difference between two rows.
func distance(a, b []float32) (d float64) {
	for i := range a {
		d = max(d, math.Abs(float64(a[i]-b[i])))
	}
	return d
}

// rowSink keeps the hidden state of every prefilled position.
type rowSink struct{ at map[int32][]float32 }

func (s *rowSink) Prefill(c backend.DriverContext, h backend.DevicePtr, rows, d int, _ []int, pos, _ []int32) error {
	all := make([]float32, rows*d)
	if err := c.Driver.MemcpyD2H(sliceAsBytes(all), h); err != nil {
		return err
	}
	for i := range rows {
		if pos[i] >= 0 { // the rest is padding
			s.at[pos[i]] = slices.Clone(all[i*d : (i+1)*d])
		}
	}
	return nil
}

func TestFamily_supports(t *testing.T) {
	all := request{images: true, mrope: true, adapters: true}
	t.Run("plain text is always possible", func(t *testing.T) { assert.NoError(t, family{}.supports(request{})) })
	t.Run("everything missing is named", func(t *testing.T) {
		assert.ErrorContains(t, family{adapters: true}.supports(all), "images, three-axis (M-RoPE) positions")
	})
	t.Run("no M-RoPE model of Flint exists", func(t *testing.T) {
		flint := familyOf(formats.ModelConfig{Architecture: "flint", RoutedExperts: 16}, false)
		assert.NoError(t, flint.supports(request{images: true, adapters: true}))
		assert.ErrorContains(t, flint.supports(all), "three-axis")
	})
	t.Run("LLaMA and both hybrids have it all", func(t *testing.T) {
		for _, c := range []formats.ModelConfig{{Architecture: "llama"}, {Architecture: "qwen35", LayerIsLinearAttn: []bool{true, false}}, {Architecture: "qwen4", Qwen4: &formats.Qwen4Config{}}} {
			assert.NoError(t, familyOf(c, false).supports(all), c.Architecture)
		}
	})
}
