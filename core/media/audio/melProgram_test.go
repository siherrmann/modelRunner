package audio

import (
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
