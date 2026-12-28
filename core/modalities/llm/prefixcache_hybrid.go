package llm

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// recurrentRegionIO moves one sequence region of a recurrent model's state between the device pools and host
// memory. K/V can be cut back to any position; this state cannot -- it is the running result of every token so
// far -- which is why a cache entry carries a checkpoint taken at one exact length.
type recurrentRegionIO struct {
	ctx         backend.DriverContext
	state, hist backend.DevicePtr // the whole pools, from region 0 on
	sites       []stateSite
}

// blobBytes is the size of one region checkpoint.
func (io *recurrentRegionIO) blobBytes() int {
	n := uint64(0)
	for _, s := range io.sites {
		n += s.per
	}
	return int(n) * 4
}

// at is region of site s in its pool.
func (io *recurrentRegionIO) at(s stateSite, region int) backend.DevicePtr {
	pool := io.state
	if s.hist {
		pool = io.hist
	}
	return pool.Offset(intconv.To[int64](s.off+intconv.To[uint64](region)*s.per)*4, intconv.To[int64](s.per)*4)
}

// zero resets region to the all-zero state a new sequence starts from.
func (io *recurrentRegionIO) zero(region int) error {
	for _, s := range io.sites {
		if err := gengine.ZeroDeviceRange(io.ctx, io.at(s, region), intconv.To[int64](s.per)*4); err != nil {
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
		n := intconv.To[int](s.per) * 4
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
		n := intconv.To[int](s.per) * 4
		if err := io.ctx.Driver.MemcpyH2D(io.at(s, region), blob[off:off+n]); err != nil {
			return fmt.Errorf("restore %s, region %d: %w", s.what, region, err)
		}
		off += n
	}
	return nil
}
