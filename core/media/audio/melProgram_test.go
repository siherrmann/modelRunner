package audio

import (
	"context"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func Test_progBuilder_slot(t *testing.T) {
	eng, ctx := newCPUEngine(t)

	t.Run("the same buffer gets the same slot", func(t *testing.T) {
		b := newProgBuilder(eng, ctx)
		p := viewPtr{size: 64}
		assert.Equal(t, b.slot(p), b.slot(p))
	})

	t.Run("two views of one allocation get their own slots", func(t *testing.T) {
		// Metal's pointers share one Uintptr (the buffer handle) across every view of an allocation; keyed on it, the
		// windowed DFT's parts all read the first part's block and the mel came out wrong.
		b := newProgBuilder(eng, ctx)
		base := viewPtr{size: 128}
		assert.NotEqual(t, b.slot(base.Offset(0, 64)), b.slot(base.Offset(64, 64)))
	})
}

// viewPtr is a device pointer whose Uintptr is its allocation, as Metal's is: views differ only in their offset.
type viewPtr struct{ off, size int64 }

func (p viewPtr) Uintptr() uintptr { return 1 }
func (p viewPtr) Size() int64      { return p.size }
func (p viewPtr) Offset(offset int64, size int64) backend.DevicePtr {
	return viewPtr{off: p.off + offset, size: size}
}
func (p viewPtr) RawPointer() uintptr { return 1 }
func (p viewPtr) OffsetBytes() int64  { return p.off }

func TestAudioProcessor_recordPerFeatureNorm(t *testing.T) {
	ap := newProcessor(t, 16000, 16, 512, 160)

	// hostNorm is NeMo's per-feature normalisation: mean over the frames, unbiased std, 1e-5 added after the sqrt
	hostNorm := func(mel [][]float32) [][]float32 {
		out := make([][]float32, len(mel))
		for m, row := range mel {
			var mean, ss float64
			for _, v := range row {
				mean += float64(v)
			}
			mean /= float64(len(row))
			for _, v := range row {
				ss += (float64(v) - mean) * (float64(v) - mean)
			}
			std := math.Sqrt(ss/float64(max(len(row)-1, 1))) + 1e-5
			out[m] = make([]float32, len(row))
			for f, v := range row {
				out[m][f] = float32((float64(v) - mean) / std)
			}
		}
		return out
	}

	for name, frames := range map[string]int{"many frames": 40, "two frames": 2, "a single frame has no spread": 1} {
		t.Run(name, func(t *testing.T) {
			sig := noise(8, frames*160+400, 0.3)
			raw, err := ap.melFrames(sig, 0, frames, 1, false)
			require.NoError(t, err)
			got, err := ap.melFrames(sig, 0, frames, 1, true)
			require.NoError(t, err)
			assert.LessOrEqual(t, maxMelDiff(hostNorm(raw), got), 2e-4)
		})
	}
}

func TestAudioProcessor_buildMelProgram(t *testing.T) {
	t.Run("gives its memory back whichever allocation fails", func(t *testing.T) {
		eng, ctx := newCPUEngine(t)
		requireNoLeak(t, ctx, func(ctx backend.DriverContext) error {
			ap := NewAudioProcessor(16000, 8, 64, 32)
			ap.Preemphasis, ap.Normalize, ap.RMSNormalizeTarget = 0.97, true, 0.1
			ap.UseGPU(eng, ctx)
			defer ap.ReleasePrograms()
			_, err := ap.Process(context.Background(), testTone(320))
			return err
		})
	})
}

func TestAudioProcessor_melProgram(t *testing.T) {
	t.Run("keeps the most recently used programs and rebuilds an evicted one", func(t *testing.T) {
		ap := newProcessor(t, 16000, 8, 64, 32)
		mel := func(frames int) [][]float32 {
			m, err := ap.melFrames(testTone(2048), 0, frames, 1, false)
			require.NoError(t, err)
			return m
		}
		first := mel(1)
		for frames := 2; frames <= melCacheCap; frames++ {
			mel(frames)
		}
		mel(1) // now the youngest; 2 is the oldest
		mel(melCacheCap + 1)
		var kept []int
		for _, k := range ap.melOrder {
			kept = append(kept, k.frames)
		}
		assert.Equal(t, []int{3, 4, 5, 6, 7, 8, 1, 9}, kept)
		assert.Len(t, ap.melProgs, melCacheCap)
		assert.Equal(t, first, mel(1))
		assert.Len(t, mel(2)[0], 2)
	})
}

func TestAudioProcessor_ReleasePrograms(t *testing.T) {
	t.Run("frees every buffer and leaves the processor usable", func(t *testing.T) {
		eng, ctx := newCPUEngine(t)
		drv := countAllocs(ctx.Driver, 0)
		ctx.Driver = drv
		ap := NewAudioProcessor(16000, 8, 64, 32)
		ap.RMSNormalizeTarget = 0.1
		ap.UseGPU(eng, ctx)
		before, err := ap.Process(context.Background(), testTone(320))
		require.NoError(t, err)
		require.Positive(t, drv.live)
		ap.ReleasePrograms()
		assert.Zero(t, drv.live)
		assert.Empty(t, ap.melProgs)
		assert.Empty(t, ap.sumProgs)
		after, err := ap.Process(context.Background(), testTone(320))
		require.NoError(t, err)
		assert.Equal(t, before, after)
	})
}
