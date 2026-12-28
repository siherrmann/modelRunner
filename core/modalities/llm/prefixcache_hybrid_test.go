package llm

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// deltaPools builds the two pools of a hybrid model on the CPU backend: two linear
// layers (5 and 2, deliberately not in order), three regions per layer, laid out
// layer-major, every float holding its own index so a misplaced copy shows.
type deltaPools struct {
	ctx         backend.DriverContext
	state, hist backend.DevicePtr
	io          *recurrentRegionIO
	stateHost   []float32
	histHost    []float32
}

const (
	deltaRegions = 3
	deltaPerS    = 4
	deltaPerH    = 2
)

func newDeltaPools(t *testing.T) *deltaPools {
	t.Helper()
	g, ctx := newCPUCtx(t)
	layers := []int{5, 2}
	stateOff := map[int]uint64{}
	histOff := map[int]uint64{}
	for i, l := range layers {
		stateOff[l] = uint64(i * deltaRegions * deltaPerS)
		histOff[l] = uint64(i * deltaRegions * deltaPerH)
	}
	p := &deltaPools{ctx: ctx}
	p.stateHost = make([]float32, len(layers)*deltaRegions*deltaPerS)
	p.histHost = make([]float32, len(layers)*deltaRegions*deltaPerH)
	for i := range p.stateHost {
		p.stateHost[i] = float32(i + 1)
	}
	for i := range p.histHost {
		p.histHost[i] = float32(1000 + i)
	}
	var err error
	p.state, err = g.Driver.Alloc(int64(len(p.stateHost) * 4))
	require.NoError(t, err)
	p.hist, err = g.Driver.Alloc(int64(len(p.histHost) * 4))
	require.NoError(t, err)
	t.Cleanup(func() { g.Driver.Free(p.state); g.Driver.Free(p.hist) })
	require.NoError(t, g.Driver.MemcpyH2D(p.state, sliceAsBytes(p.stateHost)))
	require.NoError(t, g.Driver.MemcpyH2D(p.hist, sliceAsBytes(p.histHost)))
	p.io = &recurrentRegionIO{ctx: ctx, state: p.state, hist: p.hist}
	for _, l := range []int{2, 5} {
		p.io.sites = append(p.io.sites,
			stateSite{off: stateOff[l], per: deltaPerS, what: fmt.Sprintf("DeltaNet state of layer %d", l)},
			stateSite{hist: true, off: histOff[l], per: deltaPerH, what: fmt.Sprintf("DeltaNet history of layer %d", l)})
	}
	return p
}

// read returns the current content of both pools.
func (p *deltaPools) read(t *testing.T) (state, hist []float32) {
	t.Helper()
	state = make([]float32, len(p.stateHost))
	hist = make([]float32, len(p.histHost))
	require.NoError(t, p.ctx.Driver.SynchronizeDevice())
	require.NoError(t, p.ctx.Driver.MemcpyD2H(sliceAsBytes(state), p.state))
	require.NoError(t, p.ctx.Driver.MemcpyD2H(sliceAsBytes(hist), p.hist))
	return state, hist
}

func Test_recurrentRegionIO_blobBytes(t *testing.T) {
	p := newDeltaPools(t)
	assert.Equal(t, 2*(deltaPerS+deltaPerH)*4, p.io.blobBytes())
}

func Test_recurrentRegionIO_at(t *testing.T) {
	p := newDeltaPools(t)
	t.Run("addresses one region of one site", func(t *testing.T) {
		ptr := p.io.at(stateSite{off: 12, per: deltaPerS}, 2)
		assert.Equal(t, int64(deltaPerS*4), ptr.Size())
		assert.Equal(t, p.state.Uintptr()+uintptr((12+2*deltaPerS)*4), ptr.Uintptr())
	})
	t.Run("region zero starts at the site offset", func(t *testing.T) {
		ptr := p.io.at(stateSite{hist: true, off: 6, per: deltaPerH}, 0)
		assert.Equal(t, p.hist.Uintptr()+6*4, ptr.Uintptr())
		assert.Equal(t, int64(deltaPerH*4), ptr.Size())
	})
}

func Test_recurrentRegionIO_zero(t *testing.T) {
	p := newDeltaPools(t)
	before, beforeH := p.read(t)
	require.NoError(t, p.io.zero(1))
	after, afterH := p.read(t)
	for _, layerOff := range []int{0, deltaRegions * deltaPerS} {
		for i := 0; i < deltaPerS; i++ {
			assert.Zero(t, after[layerOff+deltaPerS+i], "region 1 state is zeroed")
		}
	}
	for _, layerOff := range []int{0, deltaRegions * deltaPerH} {
		for i := 0; i < deltaPerH; i++ {
			assert.Zero(t, afterH[layerOff+deltaPerH+i], "region 1 history is zeroed")
		}
	}
	for i := range after {
		inRegion1 := (i/deltaPerS)%deltaRegions == 1
		if !inRegion1 {
			assert.Equal(t, before[i], after[i], "state float %d outside region 1 is untouched", i)
		}
	}
	for i := range afterH {
		inRegion1 := (i/deltaPerH)%deltaRegions == 1
		if !inRegion1 {
			assert.Equal(t, beforeH[i], afterH[i], "history float %d outside region 1 is untouched", i)
		}
	}
}

func Test_recurrentRegionIO_save(t *testing.T) {
	t.Run("copies state then history for each linear layer in ascending order", func(t *testing.T) {
		p := newDeltaPools(t)
		blob, err := p.io.save(1)
		require.NoError(t, err)
		require.Len(t, blob, p.io.blobBytes())
		got := make([]float32, len(blob)/4)
		copy(sliceAsBytes(got), blob)
		// layer 2 is the second one in the pools (index 1), layer 5 the first.
		want := []float32{}
		for _, idx := range []int{1, 0} {
			for i := 0; i < deltaPerS; i++ {
				want = append(want, p.stateHost[idx*deltaRegions*deltaPerS+1*deltaPerS+i])
			}
			for i := 0; i < deltaPerH; i++ {
				want = append(want, p.histHost[idx*deltaRegions*deltaPerH+1*deltaPerH+i])
			}
		}
		assert.Equal(t, want, got)
	})
	t.Run("a failing readback is reported with the layer and region", func(t *testing.T) {
		p := newDeltaPools(t)
		p.io.ctx = backend.DriverContext{Driver: failingCopyDriver{p.ctx.Driver}, Stream: p.ctx.Stream}
		blob, err := p.io.save(2)
		require.Error(t, err)
		assert.ErrorContains(t, err, "region 2")
		assert.Nil(t, blob)
	})
}

func Test_recurrentRegionIO_load(t *testing.T) {
	t.Run("a saved checkpoint restores into another region and leaves the rest alone", func(t *testing.T) {
		p := newDeltaPools(t)
		blob, err := p.io.save(0)
		require.NoError(t, err)
		before, beforeH := p.read(t)
		require.NoError(t, p.io.load(2, blob))
		after, afterH := p.read(t)
		for l := 0; l < 2; l++ {
			for i := 0; i < deltaPerS; i++ {
				assert.Equal(t, before[l*deltaRegions*deltaPerS+0*deltaPerS+i], after[l*deltaRegions*deltaPerS+2*deltaPerS+i], "state layer %d float %d", l, i)
			}
			for i := 0; i < deltaPerH; i++ {
				assert.Equal(t, beforeH[l*deltaRegions*deltaPerH+0*deltaPerH+i], afterH[l*deltaRegions*deltaPerH+2*deltaPerH+i], "history layer %d float %d", l, i)
			}
		}
		for i := range after {
			if (i/deltaPerS)%deltaRegions != 2 {
				assert.Equal(t, before[i], after[i])
			}
		}
	})
	t.Run("save then zero then load brings the state back", func(t *testing.T) {
		p := newDeltaPools(t)
		before, beforeH := p.read(t)
		blob, err := p.io.save(1)
		require.NoError(t, err)
		require.NoError(t, p.io.zero(1))
		require.NoError(t, p.io.load(1, blob))
		after, afterH := p.read(t)
		assert.Equal(t, before, after)
		assert.Equal(t, beforeH, afterH)
	})
	t.Run("a checkpoint of the wrong size is refused", func(t *testing.T) {
		p := newDeltaPools(t)
		err := p.io.load(0, make([]byte, p.io.blobBytes()-4))
		require.Error(t, err)
		assert.ErrorContains(t, err, "needs")
	})
	t.Run("a failing upload is reported with the layer and region", func(t *testing.T) {
		p := newDeltaPools(t)
		blob, err := p.io.save(0)
		require.NoError(t, err)
		p.io.ctx = backend.DriverContext{Driver: failingUploadDriver{p.ctx.Driver}, Stream: p.ctx.Stream}
		err = p.io.load(1, blob)
		require.Error(t, err)
		assert.ErrorContains(t, err, "region 1")
	})
}

// failingUploadDriver fails every host-to-device copy.
type failingUploadDriver struct{ backend.GPUDriver }

func (failingUploadDriver) MemcpyH2D(dst backend.DevicePtr, src []byte) error {
	return assert.AnError
}
