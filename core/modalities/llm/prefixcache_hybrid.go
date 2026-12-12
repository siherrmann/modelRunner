package llm

import (
	"fmt"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	"github.com/siherrmann/modelrunner/core/modalities/llm/graphs"
)

// stateSite is one per-sequence slice of a recurrent pool: the pool it lives in, the float offset of region 0
// inside it, and the floats one region holds. Both architectures that carry state lay their pools out this way
// -- a site per layer (the hybrid's DeltaNet state and causal-conv history, graphs.Qwen35DeltaNetLayout) or four
// sites per layer visit (Inkling 2's K, V and the two output convolutions, graphs.InklingConvLayout) -- so a
// region is a strided set of slices, not one contiguous range.
type stateSite struct {
	pool backend.DevicePtr
	off  uint64 // floats: where region 0 of this site starts
	per  uint64 // floats: one region of this site
	what string // names the site in an error
}

// recurrentRegionIO moves one sequence region of a recurrent model's state between the device pools and host
// memory. K/V can be cut back to any position; this state cannot -- it is the running result of every token so
// far -- which is why a cache entry carries a checkpoint taken at one exact length.
type recurrentRegionIO struct {
	ctx   backend.DriverContext
	sites []stateSite
}

// newQwenRecurrentIO describes the hybrid's pools: per linear-attention layer, its state then its conv history.
func newQwenRecurrentIO(ctx backend.DriverContext, state, hist backend.DevicePtr, stateOff, histOff map[int]uint64, perSeqState, perSeqHist uint64) *recurrentRegionIO {
	var layers []int
	for l := range stateOff {
		layers = append(layers, l)
	}
	sort.Ints(layers)
	io := &recurrentRegionIO{ctx: ctx}
	for _, l := range layers {
		io.sites = append(io.sites,
			stateSite{pool: state, off: stateOff[l], per: perSeqState, what: fmt.Sprintf("DeltaNet state of layer %d", l)},
			stateSite{pool: hist, off: histOff[l], per: perSeqHist, what: fmt.Sprintf("DeltaNet history of layer %d", l)})
	}
	return io
}

// newQwen4RecurrentIO describes Qwen4's pools: per linear-attention layer its DeltaNet state and convolution history,
// per PLE layer its convolution history (graphs.Qwen4StateLayout).
func newQwen4RecurrentIO(ctx backend.DriverContext, state, hist backend.DevicePtr, sites []graphs.Qwen4StateSite) *recurrentRegionIO {
	io := &recurrentRegionIO{ctx: ctx}
	for _, st := range sites {
		s := stateSite{pool: state, off: st.Off, per: st.PerSeq, what: fmt.Sprintf("DeltaNet state of layer %d", st.Layer)}
		switch {
		case st.PLE:
			s.pool, s.what = hist, fmt.Sprintf("PLE convolution history of layer %d", st.Layer)
		case st.Hist:
			s.pool, s.what = hist, fmt.Sprintf("DeltaNet history of layer %d", st.Layer)
		}
		io.sites = append(io.sites, s)
	}
	return io
}

// newInklingRecurrentIO describes Inkling 2's pools: per layer visit, the K and V convolution histories (state
// pool, KV width) and the attention- and FFN-output ones (history pool, hidden width).
func newInklingRecurrentIO(ctx backend.DriverContext, state, hist backend.DevicePtr, convOffs [][4]uint64, stateRow, histRow uint64) *recurrentRegionIO {
	io := &recurrentRegionIO{ctx: ctx}
	for slot, offs := range convOffs {
		for site, off := range offs {
			s := stateSite{pool: state, off: off, per: stateRow, what: fmt.Sprintf("Inkling conv history of slot %d site %d", slot, site)}
			if site >= 2 {
				s.pool, s.per = hist, histRow
			}
			io.sites = append(io.sites, s)
		}
	}
	return io
}

// blobBytes is the size of one region checkpoint.
func (io *recurrentRegionIO) blobBytes() int {
	n := uint64(0)
	for _, s := range io.sites {
		n += s.per
	}
	return int(n) * 4
}

func (io *recurrentRegionIO) at(s stateSite, region int) backend.DevicePtr {
	return s.pool.Offset(int64(s.off+uint64(region)*s.per)*4, int64(s.per)*4)
}

// zero resets region to the all-zero state a new sequence starts from.
func (io *recurrentRegionIO) zero(region int) error {
	for _, s := range io.sites {
		if err := gengine.ZeroDeviceRange(io.ctx, io.at(s, region), int64(s.per)*4); err != nil {
			return fmt.Errorf("zero %s, region %d: %w", s.what, region, err)
		}
	}
	return nil
}

// save copies region to host memory, site by site in order.
func (io *recurrentRegionIO) save(region int) ([]byte, error) {
	if err := io.ctx.Driver.SynchronizeDevice(); err != nil {
		return nil, err
	}
	blob := make([]byte, io.blobBytes())
	off := 0
	for _, s := range io.sites {
		n := int(s.per) * 4
		if err := io.ctx.Driver.MemcpyD2H(blob[off:off+n], io.at(s, region)); err != nil {
			return nil, fmt.Errorf("save %s, region %d: %w", s.what, region, err)
		}
		off += n
	}
	return blob, nil
}

// load writes a checkpoint taken by save back into region.
func (io *recurrentRegionIO) load(region int, blob []byte) error {
	if len(blob) != io.blobBytes() {
		return fmt.Errorf("recurrent checkpoint is %d bytes, this pool needs %d", len(blob), io.blobBytes())
	}
	off := 0
	for _, s := range io.sites {
		n := int(s.per) * 4
		if err := io.ctx.Driver.MemcpyH2D(io.at(s, region), blob[off:off+n]); err != nil {
			return fmt.Errorf("restore %s, region %d: %w", s.what, region, err)
		}
		off += n
	}
	return nil
}
