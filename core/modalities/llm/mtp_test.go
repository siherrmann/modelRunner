package llm

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// patientLedger never stops a draft for what it costs, so that a test does not depend on how fast it runs.
func patientLedger(mr *ModelRunner) {
	mr.ledgerOnce.Do(func() { mr.ledger = newSpecLedger() })
	for n := range 8 {
		mr.ledger.plain[n], mr.ledger.plainRan[n] = 1e9, true
	}
}

func TestDraftHeadBeside(t *testing.T) {
	path, model := writeTinyNemoChonkGGUF(t, 7, nil)
	open := func(t *testing.T, p string) *gguf.Reader {
		r, err := gguf.ParseFile(p)
		require.NoError(t, err)
		t.Cleanup(func() { _ = r.Close() })
		return r
	}
	beside := filepath.Join(filepath.Dir(path), "mtp-"+filepath.Base(path))
	t.Run("nothing there", func(t *testing.T) { assert.Empty(t, draftHeadBeside(path, open(t, path))) })
	head, err := os.ReadFile(writeTinyDraftHead(t, 8, model))
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(beside, head, 0o644))
	t.Run("found and loaded", func(t *testing.T) {
		assert.Equal(t, beside, draftHeadBeside(path, open(t, path)))
		assert.True(t, loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, DraftHeadPath: "auto"}).mtpOn())
	})
	t.Run("a model whose head has no graph", func(t *testing.T) {
		llama := writeMultiLayerLlamaGGUFSeeded(t, 2, 7)
		require.NoError(t, os.WriteFile(filepath.Join(filepath.Dir(llama), "mtp-"+filepath.Base(llama)), head, 0o644))
		assert.Empty(t, draftHeadBeside(llama, open(t, llama)))
		assert.False(t, loadMultiLayer(t, llama, RunnerOptions{Platform: gpuer.PLATFORM_CPU, DraftHeadPath: "auto"}).mtpOn())
		_, err := NewModelRunner(path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, DraftHeadPath: "missing.gguf"})
		assert.ErrorContains(t, err, "draft head")
	})
}

func TestModelRunner_mtpOn(t *testing.T) {
	path, model := writeTinyNemoChonkGGUF(t, 7, nil)
	mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, DraftHeadPath: writeTinyDraftHead(t, 8, model)})
	t.Run("on by itself, off by request or for another draft", func(t *testing.T) {
		assert.True(t, mr.mtpOn())
		mr.EnableJacobi = true
		assert.False(t, mr.mtpOn())
		mr.EnableJacobi, mr.DraftHead = false, false
		assert.False(t, mr.mtpOn())
	})
	t.Run("a model without a head", func(t *testing.T) {
		assert.False(t, loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU}).mtpOn())
	})
}

// TestMtpHead_draft runs whole generations. The draft of every round has to be the one of the reference, and the answer the one without drafts.
func TestMtpHead_draft(t *testing.T) {
	path, model := writeTinyNemoChonkGGUF(t, 7, nil)
	draftPath := writeTinyDraftHead(t, 8, model)
	prompts := ncPrompts()
	const newTokens = 12
	ids, sure := ncGreedy(model, prompts, newTokens)
	batch := make([][]int32, len(prompts))
	for i, p := range prompts {
		batch[i] = toInt32(p)
	}
	setForTest(t, &prefillTileForce, 8)
	for _, platform := range tfSupportedPlatforms(t) {
		t.Run(platform.String(), func(t *testing.T) {
			load := func(t *testing.T, head string, experts ExpertOptions) *ModelRunner {
				mr := loadMultiLayer(t, path, RunnerOptions{Platform: platform, KVQuant: "fp32", KVBudgetBytes: 64 << 20, DraftHeadPath: head, Experts: experts})
				patientLedger(mr)
				return mr
			}
			for name, experts := range map[string]ExpertOptions{"by_the_rule": {}, "warm": {VRAMBytes: -1}} {
				t.Run("experts_"+name, func(t *testing.T) {
					mr, compared, long, taken := load(t, draftPath, experts), 0, 0, 0
					for i, p := range prompts {
						seen := map[int][]int32{} // by the number of tokens in front of the draft
						mr.onDraft = func(_ int, pos int32, d []int32) { seen[int(pos)+1] = slices.Clone(d) }
						var stats BatchedStats
						got, err := mr.GenerateBatched(context.Background(), batch[i:i+1], text.SamplingConfig{TopP: 1}, newTokens, nil, &stats, nil)
						require.NoError(t, err)
						assert.True(t, hasTokenPrefix(got[0], ids[i][:sure[i]]), "prompt %d: want %v, got %q", i, ids[i][:sure[i]], got[0])
						for n, d := range seen {
							if n < len(p) || n-len(p) > sure[i] {
								continue
							}
							model.tied = math.Inf(1)
							want := model.guess(append(slices.Clone(p), ids[i][:n-len(p)]...), mtpWindow)
							if model.tied < ncLead/20 {
								continue
							}
							compared++
							if len(want) > 1 {
								long++
							}
							assert.Equal(t, want, toInts(d), "prompt %d behind %d tokens", i, n)
						}
						taken += stats.SpecAccepted
					}
					t.Logf("%d drafts compared, %d of several tokens, %d tokens taken over", compared, long, taken)
					assert.Greater(t, long, 5)
				})
			}
			t.Run("a batch answers like without drafts", func(t *testing.T) {
				run := func(head string) []string {
					got, err := load(t, head, ExpertOptions{}).GenerateBatched(context.Background(), batch, text.SamplingConfig{TopP: 1}, newTokens, nil, nil, nil)
					require.NoError(t, err)
					return got
				}
				plain, drafted := run(""), run(draftPath)
				for i := range plain {
					assert.True(t, hasTokenPrefix(drafted[i], ids[i][:sure[i]]), "prompt %d: %q, %q", i, plain[i], drafted[i])
				}
			})
		})
	}
}

// toInts and toInt32 turn token ids into each other's type.
func toInts(d []int32) (out []int) {
	for _, v := range d {
		out = append(out, int(v))
	}
	return out
}

// tfEncode is the inverse of tfDecode.
func tfEncode(s string) []int32 { return toInt32(llmtest.Parse(s)) }

func TestMtpProposer_draft(t *testing.T) {
	t.Run("a draft is handed out once and not longer than asked for", func(t *testing.T) {
		p := &mtpProposer{next: []int32{4, 5, 6}}
		assert.Equal(t, []int32{4, 5}, p.draft(1, 2))
		assert.Empty(t, p.draft(1, 2))
	})
}

// TestMtpHead_remember lets the K/V of the head go through everything that moves or resumes the K/V of a row: the answers stay the ones without the head,
// and the guesses are the ones of a run that computed everything afresh.
func TestMtpHead_remember(t *testing.T) {
	path, model := writeTinyNemoChonkGGUF(t, 7, nil)
	draftPath := writeTinyDraftHead(t, 8, model)
	setForTest(t, &prefillTileForce, 8)
	var prompts [][]int32
	for _, p := range ncPrompts() {
		prompts = append(prompts, toInt32(p))
	}
	// run answers the prompts and then a second turn behind each answer.
	run := func(t *testing.T, o RunnerOptions, prompts [][]int32, slots int) (answers, guesses []string, cached int) {
		o.Platform, o.KVQuant, o.KVBudgetBytes = gpuer.PLATFORM_CPU, "fp32", 64<<20
		mr := loadMultiLayer(t, path, o)
		patientLedger(mr)
		for turn := range 2 {
			mr.onDraft = func(_ int, pos int32, d []int32) { guesses = append(guesses, fmt.Sprint(turn, pos, d)) }
			var stats BatchedStats
			got, err := mr.GenerateBatched(context.Background(), prompts, text.SamplingConfig{TopP: 1}, 12, nil, &stats, &BatchedExtras{ImageTokenID: -1, Slots: slots})
			require.NoError(t, err)
			answers, cached = append(answers, got...), cached+stats.CachedTokens
			next := make([][]int32, len(prompts))
			for i := range prompts {
				next[i] = append(append(slices.Clone(prompts[i]), tfEncode(got[i])...), 3, 5, 7)
			}
			prompts = next
		}
		return answers, guesses, cached
	}
	for name, c := range map[string]struct {
		o       RunnerOptions
		prompts [][]int32
	}{
		"the prefix cache": {RunnerOptions{KVCacheSeqs: 4}, prompts},
		"the chunk store":  {RunnerOptions{ChunkStoreDir: t.TempDir()}, prompts[len(prompts)-1:]}, // keeps one conversation
	} {
		t.Run("a second turn from "+name, func(t *testing.T) {
			plain, _, _ := run(t, RunnerOptions{}, c.prompts, 0)
			_, fresh, _ := run(t, RunnerOptions{DraftHeadPath: draftPath}, c.prompts, 0)
			c.o.DraftHeadPath = draftPath
			answers, guesses, cached := run(t, c.o, c.prompts, 0)
			assert.Equal(t, plain, answers)
			assert.Positive(t, cached)
			assert.NotEmpty(t, guesses)
			assert.ElementsMatch(t, fresh, guesses)
		})
	}
	t.Run("requests that take over the places of finished ones", func(t *testing.T) {
		plain, _, _ := run(t, RunnerOptions{}, prompts, 2)
		answers, guesses, _ := run(t, RunnerOptions{DraftHeadPath: draftPath}, prompts, 2)
		assert.Equal(t, plain, answers)
		assert.NotEmpty(t, guesses)
	})
}

func TestMtpProposer_advance(t *testing.T) {
	t.Run("never keeps a draft for the next round", func(t *testing.T) {
		assert.False(t, (&mtpProposer{next: []int32{4}}).advance(nil, 0, nil, 0, 0))
	})
}

func TestMtpProposer_observe(t *testing.T) {
	t.Run("leaves the draft alone", func(t *testing.T) {
		p := &mtpProposer{next: []int32{4}}
		p.observe([]int32{5})
		assert.Equal(t, []int32{4}, p.next)
	})
}

// headBench is a draft head of two slots on a loaded toy, with an activation pool of its own whose embeddings and runs are only noted.
type headBench struct {
	*mtpHead
	model    *ncModel
	embedded [][]int32
	ran      [][]int32
}

func newHeadBench(t *testing.T) *headBench {
	t.Helper()
	path, model := writeTinyNemoChonkGGUF(t, 7, nil)
	mr := loadMultiLayer(t, path, RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, DraftHeadPath: writeTinyDraftHead(t, 8, model)})
	driver := mr.Gpuer.Driver
	alloc := func(floats int) backend.DevicePtr {
		p, err := driver.Alloc(int64(floats) * 4)
		require.NoError(t, err)
		t.Cleanup(func() { _ = driver.Free(p) })
		return p
	}
	previous := mr.actPool
	mr.actPool = alloc(1 << 20)
	t.Cleanup(func() { mr.actPool = previous })
	stream, err := driver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { driver.DestroyStream(stream) })
	b := &headBench{model: model}
	cfg := mr.Extractor.GetModelConfig()
	b.mtpHead, err = newMTPHead(mtpHead{
		mr: mr, ctx: backend.DriverContext{Driver: driver, Stream: stream}, layer: cfg.Trunk(), hiddenDim: ncH, vocab: ncVocab, sparseFrom: 1 << 20, logits: alloc(2 * ncVocab),
		shape: func(nb, t int, _ bool) graphs.NemoChonkConfig {
			c := nemoChonkGraphConfig(cfg)
			c.BatchB, c.RowsPerSeq, c.PoolBatch, c.Experts = nb, t, 2, mr.experts.formats()
			return c
		},
		embed: func(_, ids backend.DevicePtr, rows int) error {
			got := make([]int32, rows)
			b.embedded = append(b.embedded, got)
			return driver.MemcpyD2H(sliceAsBytes(got), ids)
		},
		run: func(_ []programPiece, _, _, _ int, pos []int32) error {
			b.ran = append(b.ran, slices.Clone(pos))
			return nil
		},
	}, 2, 4, func(p backend.DevicePtr) backend.DevicePtr { t.Cleanup(func() { _ = driver.Free(p) }); return p })
	require.NoError(t, err)
	t.Cleanup(b.release)
	return b
}

// put and get move rows of the hidden width between the host and a buffer.
func (b *headBench) put(t *testing.T, to backend.DevicePtr, rows ...[]float32) {
	require.NoError(t, b.ctx.Driver.MemcpyH2D(to, sliceAsBytes(slices.Concat(rows...))))
}

func (b *headBench) get(t *testing.T, from backend.DevicePtr) []float32 {
	got := make([]float32, ncH)
	require.NoError(t, b.ctx.Driver.MemcpyD2H(sliceAsBytes(got), from))
	return got
}

func TestNewMTPHead(t *testing.T) {
	t.Run("nothing to draft from yet", func(t *testing.T) {
		b := newHeadBench(t)
		assert.Equal(t, []bool{false, false}, b.valid)
		drafts, err := b.draft(3, []int32{1, 2}, []int32{4, 4}, func(int) bool { return true })
		require.NoError(t, err)
		assert.Equal(t, [][]int32{nil, nil}, drafts)
		assert.Empty(t, b.ran)
	})
}

func TestMtpHead_release(t *testing.T) {
	t.Run("no head", func(t *testing.T) { assert.NotPanics(t, func() { (*mtpHead)(nil).release() }) })
	t.Run("twice", func(t *testing.T) {
		b := newHeadBench(t)
		assert.NotPanics(t, func() { b.release(); b.release() })
	})
}

func TestMtpHead_program(t *testing.T) {
	b := newHeadBench(t)
	t.Run("every shape is built once", func(t *testing.T) {
		one, err := b.program(mtpShape{nb: 1, t: 1})
		require.NoError(t, err)
		again, err := b.program(mtpShape{nb: 1, t: 1})
		require.NoError(t, err)
		require.NotEmpty(t, one.pieces)
		assert.Same(t, one.pieces[0].prog, again.pieces[0].prog)
		_, err = b.program(mtpShape{nb: 1, t: 2, remember: true})
		require.NoError(t, err)
		assert.Len(t, b.programs, 2)
	})
}

func TestMtpHead_at(t *testing.T) {
	t.Run("rows from an offset on", func(t *testing.T) {
		b := newHeadBench(t)
		row := slices.Repeat([]float32{3}, ncH)
		b.put(t, b.at(100, 1), row)
		assert.Equal(t, row, b.get(t, b.mr.actPool.Offset(400, ncH*4)))
		assert.EqualValues(t, 2*ncH*4, b.at(100, 2).Size())
	})
}

func TestMtpHead_lookup(t *testing.T) {
	t.Run("the ids on the device", func(t *testing.T) {
		b := newHeadBench(t)
		require.NoError(t, b.lookup([]int32{7, 9, 2}, 0))
		assert.Equal(t, [][]int32{{7, 9, 2}}, b.embedded)
	})
}

func TestMtpHead_keep(t *testing.T) {
	t.Run("a row of the tile", func(t *testing.T) {
		b := newHeadBench(t)
		row := slices.Repeat([]float32{5}, ncH)
		b.put(t, b.at(ncH, 1), row)
		require.NoError(t, b.keep(0, 1))
		assert.Equal(t, []bool{true, false}, b.valid)
		assert.Equal(t, row, b.get(t, b.hidden))
	})
}

func TestMtpHead_move(t *testing.T) {
	t.Run("a slot goes to another place", func(t *testing.T) {
		b := newHeadBench(t)
		row := slices.Repeat([]float32{5}, ncH)
		b.put(t, b.hidden.Offset(ncH*4, ncH*4), row)
		b.valid[1] = true
		require.NoError(t, b.move(0, 1))
		assert.Equal(t, []bool{true, false}, b.valid)
		assert.Equal(t, row, b.get(t, b.hidden))
	})
}

func TestMtpHead_choose(t *testing.T) {
	t.Run("the likeliest token of every row", func(t *testing.T) {
		b := newHeadBench(t)
		head, rows := b.model.t["output.weight"], make([][]float32, 2)
		for i, token := range []int{3, 11} {
			for _, v := range head.v[token*ncH:][:ncH] { // looks like the token itself
				rows[i] = append(rows[i], float32(4*v))
			}
		}
		b.put(t, b.at(0, 2), rows...)
		prob, best := make([]float32, 2), make([]int32, 2)
		require.NoError(t, b.choose(2, prob, best))
		for i, row := range rows {
			h := make([]float64, ncH)
			for j, v := range row {
				h[j] = float64(v)
			}
			want := ncSoftmax(head.mul(h))
			at := slices.Index(want, slices.Max(want))
			assert.EqualValues(t, at, best[i])
			assert.InDelta(t, want[at], prob[i], 1e-3)
		}
	})
}
