package tensor

import "errors"

// fakeHome is an in-memory Residency that records which calls reached it and
// can be told to fail the download.
type fakeHome struct {
	devData  []float32
	fail     bool
	released int
	zeroed   int
}

// ToHost copies devData into t.Data or fails when told to.
func (h *fakeHome) ToHost(t *T) error {
	if h.fail {
		return errors.New("download broken")
	}
	t.Data = append([]float32(nil), h.devData...)
	return nil
}

// Release counts the release and drops the device buffer.
func (h *fakeHome) Release(t *T) {
	h.released++
	t.Dev = nil
}

// ZeroDev counts the call and clears the device copy.
func (h *fakeHome) ZeroDev(t *T) {
	h.zeroed++
	clear(h.devData)
}
