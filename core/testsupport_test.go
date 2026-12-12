package core

import (
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/siherrmann/modelrunner/core/formats"
)

// newCPUDriver returns an initialized CPU driver plus a stream, both cleaned up with the test.
func newCPUDriver(t *testing.T) (backend.GPUDriver, backend.Stream) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	t.Cleanup(func() { d.Close() })

	stream, err := d.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { d.DestroyStream(stream) })
	return d, stream
}

// memoryTensorProvider is a tiny in-memory TensorFloat32Provider.
type memoryTensorProvider struct {
	tensors map[string][]float32
}

func (m *memoryTensorProvider) HasTensor(name string) bool {
	_, ok := m.tensors[name]
	return ok
}

func (m *memoryTensorProvider) TensorNames() []string {
	names := make([]string, 0, len(m.tensors))
	for k := range m.tensors {
		names = append(names, k)
	}
	return names
}

func (m *memoryTensorProvider) GetTensorFloat32(name string) ([]float32, error) {
	if t, ok := m.tensors[name]; ok {
		return t, nil
	}
	return nil, fmt.Errorf("tensor not found: %s", name)
}

// assertRunnerContract verifies the behaviour every Runner implementation must
// show: Run returns what it produced and reports (not swallows) errors, Close
// is callable. Runner is an interface-only file (no functions), so its former
// contract scenarios live here as a reusable helper for implementations.
func assertRunnerContract(t *testing.T, r Runner, wantOut any, wantErr error) {
	t.Helper()
	out, err := r.Run(context.Background(), "in")
	if wantErr != nil {
		assert.Nil(t, out)
		assert.ErrorIs(t, err, wantErr)
	} else {
		require.NoError(t, err)
		assert.Equal(t, wantOut, out)
	}
	assert.NoError(t, r.Close())
}

// shapedTensorProvider is a memoryTensorProvider that also reports tensor shapes
// (as the safetensors and GGUF readers do) and counts tensor reads.
type shapedTensorProvider struct {
	memoryTensorProvider
	dims  map[string][]uint64
	reads int
}

func (s *shapedTensorProvider) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	d, ok := s.dims[name]
	if !ok {
		return formats.TensorInfo{}, false
	}
	return formats.TensorInfo{Name: name, Dims: d}, true
}

func (s *shapedTensorProvider) GetTensorFloat32(name string) ([]float32, error) {
	s.reads++
	return s.memoryTensorProvider.GetTensorFloat32(name)
}

// newLazyLoader builds a LazyUpload loader over a shapedTensorProvider on the CPU driver.
func newLazyLoader(t *testing.T, tensors map[string][]float32, dims map[string][]uint64) (*ModelLoader, *shapedTensorProvider) {
	t.Helper()
	bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = bmr.Close() })
	prov := &shapedTensorProvider{memoryTensorProvider: memoryTensorProvider{tensors: tensors}, dims: dims}
	wm := NewModelLoaderWithProvider(bmr, prov, nil)
	wm.LazyUpload = true
	t.Cleanup(wm.Close)
	return wm, prov
}
