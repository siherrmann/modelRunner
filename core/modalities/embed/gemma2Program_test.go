package embed

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer/backend"
)

func Test_gemma2Batch_slot(t *testing.T) {
	g := newCPUGpuer(t)
	newBatch := func() *gemma2Batch {
		b := &gemma2Batch{eng: g.Engine, ctx: backend.DriverContext{Driver: g.Driver}}
		b.beginRec()
		return b
	}

	t.Run("nil stays nil", func(t *testing.T) {
		assert.Nil(t, newBatch().slot(nil))
	})

	t.Run("the same buffer gets the same slot", func(t *testing.T) {
		b := newBatch()
		p := viewPtr{size: 64}
		assert.Equal(t, b.slot(p), b.slot(p))
	})

	t.Run("two views of one allocation get their own slots", func(t *testing.T) {
		b := newBatch()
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
