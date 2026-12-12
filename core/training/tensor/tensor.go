// Package tensor is the one data type the trainer moves between ops: a dense
// row-major float32 array with a shape, plus an optional integer side-channel
// for token ids.
//
// A tensor can live on the host (Data), on a device (Dev), or both. Residency is
// tracked by two flags so ops written for the host never see a stale buffer:
// the executor calls Host() on every input of a host op, and a device op marks
// its outputs HostStale so the next host reader downloads them. Code that
// modifies Data in place must call Touch() afterwards so a cached device copy is
// re-uploaded.
package tensor

import "fmt"

// Residency is implemented by the device session that owns a tensor's device
// buffer.
type Residency interface {
	// ToHost downloads t's device buffer into t.Data (allocating it).
	ToHost(t *T) error
	// Release frees t's device buffer.
	Release(t *T)
	// ZeroDev zeroes the device buffer in place.
	ZeroDev(t *T)
}

// T is a dense row-major float32 tensor.
//
// IDs carries integer data (token ids, target ids) next to Data. For a target
// tensor, IDs[i] is the id to predict at position i and Data[i] is that
// position's loss weight (0 masks it out of the loss, 1 is a normal token,
// other values weight it).
type T struct {
	Shape []int
	Data  []float32
	IDs   []int32

	// Device residency; all zero for a plain host tensor.
	Dev       any       // opaque device buffer owned by Home
	Home      Residency // nil when never on a device
	HostStale bool      // the device copy is newer; Data is not valid
	DevStale  bool      // the host copy is newer; Dev must be re-uploaded
	Transient bool      // allocated by a device run; the executor may free it
}

// New returns a zeroed tensor of the given shape.
func New(shape ...int) *T {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return &T{Shape: append([]int(nil), shape...), Data: make([]float32, n)}
}

// FromData wraps data (not copied) as a tensor of the given shape.
func FromData(data []float32, shape ...int) *T {
	n := 1
	for _, d := range shape {
		n *= d
	}
	if n != len(data) {
		panic(fmt.Sprintf("tensor.FromData: shape %v needs %d elements, got %d", shape, n, len(data)))
	}
	return &T{Shape: append([]int(nil), shape...), Data: data}
}

// Ids builds a token-id tensor of length len(ids).
func Ids(ids []int32) *T {
	return &T{Shape: []int{len(ids)}, IDs: ids}
}

// Size is the number of float elements.
func (t *T) Size() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// Cols is the length of the last dimension.
func (t *T) Cols() int {
	if len(t.Shape) == 0 {
		return 1
	}
	return t.Shape[len(t.Shape)-1]
}

// Rows is the product of every dimension but the last.
func (t *T) Rows() int {
	if len(t.Shape) == 0 {
		return 1
	}
	n := 1
	for _, d := range t.Shape[:len(t.Shape)-1] {
		n *= d
	}
	return n
}

// Host makes Data valid (downloading from the device if needed) and returns it.
func (t *T) Host() []float32 {
	if t.HostStale {
		if t.Home == nil {
			panic("tensor: host copy is stale but the tensor has no device owner")
		}
		if err := t.Home.ToHost(t); err != nil {
			panic(fmt.Sprintf("tensor: download failed: %v", err))
		}
		t.HostStale = false
	}
	return t.Data
}

// Touch records that Data was modified on the host, so a device copy is stale.
func (t *T) Touch() {
	if t.Dev != nil {
		t.DevStale = true
	}
}

// Free releases the device buffer of a transient tensor. It is a no-op for a
// persistent one (parameters, graph inputs) and for a host-only tensor.
func (t *T) Free() {
	if t.Transient && t.Home != nil && t.Dev != nil {
		t.Home.Release(t)
	}
}

// Clone deep-copies the tensor onto the host.
func (t *T) Clone() *T {
	c := &T{Shape: append([]int(nil), t.Shape...)}
	if d := t.Host(); d != nil {
		c.Data = append([]float32(nil), d...)
	}
	if t.IDs != nil {
		c.IDs = append([]int32(nil), t.IDs...)
	}
	return c
}

// Zero clears the tensor (host and device).
func (t *T) Zero() {
	if t.Home != nil && t.Dev != nil {
		t.Home.ZeroDev(t) // clear the device buffer without a transfer
		t.HostStale, t.DevStale = true, false
		return
	}
	if t.Data != nil {
		clear(t.Data)
		t.HostStale = false
	} else if t.HostStale {
		t.Data = make([]float32, t.Size())
		t.HostStale = false
	}
	t.Touch()
}

// AddInPlace does t += o on the host.
func (t *T) AddInPlace(o *T) {
	td, od := t.Host(), o.Host()
	if len(td) != len(od) {
		panic(fmt.Sprintf("tensor.AddInPlace: size mismatch %d vs %d", len(td), len(od)))
	}
	for i, v := range od {
		td[i] += v
	}
	t.Touch()
}

// View returns a tensor sharing Data with a new shape (host only).
func (t *T) View(shape ...int) *T {
	n := 1
	for _, d := range shape {
		n *= d
	}
	if n != t.Size() {
		panic(fmt.Sprintf("tensor.View: shape %v needs %d elements, have %d", shape, n, t.Size()))
	}
	return &T{Shape: append([]int(nil), shape...), Data: t.Host(), IDs: t.IDs}
}
