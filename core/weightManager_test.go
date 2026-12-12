package core

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	bmocks "github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/resolver"
	"github.com/siherrmann/modelrunner/model"
)

// newLoader builds a ModelLoader over an in-memory provider and the CPU driver.
func newLoader(t *testing.T, tensors map[string][]float32) *ModelLoader {
	t.Helper()
	bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = bmr.Close() })
	wm := NewModelLoaderWithProvider(bmr, &memoryTensorProvider{tensors: tensors}, nil)
	t.Cleanup(wm.Close)
	return wm
}

// spatialTensors is a full SpatialTransformer / ResNet / attention weight set.
func spatialTensors() map[string][]float32 {
	return map[string][]float32{
		"model.diffusion_model.input_blocks.0.0.weight": {1, 2, 3, 4},
		"model.diffusion_model.input_blocks.0.0.bias":   {0.1, 0.2},
		"conv1.weight": {1, 1}, "conv1.bias": {0.5},
		"norm1.weight": {1, 1}, "norm1.bias": {0},
		"linear1.weight": {2, 2}, "linear1.bias": {0.1},
		"attn.to_q.weight": {1, 1}, "attn.to_k.weight": {1, 1},
		"attn.to_v.weight": {1, 1}, "attn.to_out.0.weight": {1, 1},
		"resnet.in_layers.0.weight": {1, 1}, "resnet.in_layers.0.bias": {0.1},
		"resnet.in_layers.2.weight": {1, 1}, "resnet.in_layers.2.bias": {0.1},
		"resnet.out_layers.0.weight": {1, 1}, "resnet.out_layers.0.bias": {0.1},
		"resnet.out_layers.3.weight": {1, 1}, "resnet.out_layers.3.bias": {0.1},
		"spatial.norm.weight":    {1, 1},
		"spatial.proj_in.weight": {1, 1}, "spatial.proj_in.bias": {1, 2, 3},
		"spatial.transformer_blocks.0.norm1.weight":         {1, 1},
		"spatial.transformer_blocks.0.attn1.to_q.weight":    {1, 1},
		"spatial.transformer_blocks.0.attn1.to_k.weight":    {1, 1},
		"spatial.transformer_blocks.0.attn1.to_v.weight":    {1, 1},
		"spatial.transformer_blocks.0.norm2.weight":         {1, 1},
		"spatial.transformer_blocks.0.attn2.to_q.weight":    {1, 1},
		"spatial.transformer_blocks.0.attn2.to_k.weight":    {1, 1},
		"spatial.transformer_blocks.0.attn2.to_v.weight":    {1, 1},
		"spatial.transformer_blocks.0.norm3.weight":         {1, 1},
		"spatial.transformer_blocks.0.ff.net.0.proj.weight": {1, 1},
		"spatial.transformer_blocks.0.ff.net.2.weight":      {1, 1},
		"spatial.proj_out.weight":                           {1, 1},
	}
}

func TestOffloadStorage_String(t *testing.T) {
	tests := []struct {
		name string
		in   OffloadStorage
		want string
	}{
		{"ram", OFFLOAD_RAM, "ram"},
		{"disk", OFFLOAD_DISK, "disk"},
		{"vram", OFFLOAD_VRAM, "vram"},
		{"unknown defaults to ram", OffloadStorage(99), "ram"},
		{"negative defaults to ram", OffloadStorage(-1), "ram"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.in.String())
		})
	}
}

func TestParseOffloadStorage(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		want    OffloadStorage
		wantErr bool
	}{
		{"vram", "vram", OFFLOAD_VRAM, false},
		{"gpu alias", "gpu", OFFLOAD_VRAM, false},
		{"ram", "ram", OFFLOAD_RAM, false},
		{"empty is ram", "", OFFLOAD_RAM, false},
		{"disk", "disk", OFFLOAD_DISK, false},
		{"flash is no longer a mode", "flash", OFFLOAD_RAM, true},
		{"case and whitespace insensitive", "  VRAM \n", OFFLOAD_VRAM, false},
		{"invalid", "invalid_mode", OFFLOAD_RAM, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ParseOffloadStorage(tt.in)
			assert.Equal(t, tt.want, got)
			if tt.wantErr {
				assert.ErrorContains(t, err, "unknown offload storage mode")
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestFloat32ToBytes(t *testing.T) {
	t.Run("length is four bytes per float", func(t *testing.T) {
		raw := Float32ToBytes([]float32{1.0, 2.5, -3.14, 42.0})
		assert.Len(t, raw, 16)
	})
	t.Run("little endian IEEE754 of 1.0", func(t *testing.T) {
		assert.Equal(t, []byte{0x00, 0x00, 0x80, 0x3f}, Float32ToBytes([]float32{1.0}))
	})
	t.Run("nil and empty give nil", func(t *testing.T) {
		assert.Nil(t, Float32ToBytes(nil))
		assert.Nil(t, Float32ToBytes([]float32{}))
	})
	t.Run("aliases the input memory", func(t *testing.T) {
		in := []float32{1}
		raw := Float32ToBytes(in)
		in[0] = 2
		assert.Equal(t, []byte{0x00, 0x00, 0x00, 0x40}, raw)
	})
}

func TestBytesToFloat32(t *testing.T) {
	t.Run("roundtrip", func(t *testing.T) {
		floats := []float32{1.0, 2.5, -3.14, 42.0}
		assert.Equal(t, floats, BytesToFloat32(Float32ToBytes(floats)))
	})
	t.Run("nil and empty give nil", func(t *testing.T) {
		assert.Nil(t, BytesToFloat32(nil))
		assert.Nil(t, BytesToFloat32([]byte{}))
	})
	t.Run("trailing partial float is dropped", func(t *testing.T) {
		raw := append(append([]byte{}, Float32ToBytes([]float32{7})...), 0xff, 0xff)
		assert.Equal(t, []float32{7}, BytesToFloat32(raw))
	})
}

func TestNewBaseModelRunner(t *testing.T) {
	t.Run("cpu platform", func(t *testing.T) {
		bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_DISK, true)
		require.NoError(t, err)
		require.NotNil(t, bmr)
		defer bmr.Close()
		assert.Equal(t, gpuer.PLATFORM_CPU, bmr.Platform)
		assert.Equal(t, OFFLOAD_DISK, bmr.Offload)
		assert.True(t, bmr.Verbose)
		require.NotNil(t, bmr.Gpuer)
		assert.NotNil(t, bmr.Gpuer.Driver)
	})
}

func TestBaseModelRunner_Close(t *testing.T) {
	t.Run("real cpu runner", func(t *testing.T) {
		bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
		require.NoError(t, err)
		assert.NoError(t, bmr.Close())
	})
	t.Run("nil Gpuer or Driver is a no-op", func(t *testing.T) {
		assert.NoError(t, (&BaseModelRunner{}).Close())
		assert.NoError(t, (&BaseModelRunner{Gpuer: &gpuer.Gpuer{}}).Close())
	})
	t.Run("synchronizes the device", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		drv.EXPECT().SynchronizeDevice().Return(nil).Once()
		bmr := &BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv}}
		assert.NoError(t, bmr.Close())
	})
	t.Run("propagates sync error", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		wantErr := errors.New("device lost")
		drv.EXPECT().SynchronizeDevice().Return(wantErr).Once()
		bmr := &BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv}}
		assert.ErrorIs(t, bmr.Close(), wantErr)
	})
}

func TestBaseModelRunner_Sync(t *testing.T) {
	t.Run("real cpu runner", func(t *testing.T) {
		bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
		require.NoError(t, err)
		defer bmr.Close()
		assert.NoError(t, bmr.Sync())
	})
	t.Run("nil Gpuer or Driver is a no-op", func(t *testing.T) {
		assert.NoError(t, (&BaseModelRunner{}).Sync())
		assert.NoError(t, (&BaseModelRunner{Gpuer: &gpuer.Gpuer{}}).Sync())
	})
	t.Run("propagates sync error", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		wantErr := errors.New("device lost")
		drv.EXPECT().SynchronizeDevice().Return(wantErr).Once()
		bmr := &BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv}}
		assert.ErrorIs(t, bmr.Sync(), wantErr)
	})
}

func TestBaseModelRunner_CreateDeviceBuffer(t *testing.T) {
	t.Run("allocates on cpu driver", func(t *testing.T) {
		bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
		require.NoError(t, err)
		defer bmr.Close()
		buf, err := bmr.CreateDeviceBuffer(1024)
		require.NoError(t, err)
		require.NotNil(t, buf)
		assert.Equal(t, int64(1024), buf.Size())
		assert.NoError(t, bmr.Gpuer.Driver.Free(buf))
	})
	t.Run("uninitialized runner errors", func(t *testing.T) {
		buf, err := (&BaseModelRunner{}).CreateDeviceBuffer(8)
		assert.ErrorContains(t, err, "uninitialized")
		assert.Nil(t, buf)
		buf, err = (&BaseModelRunner{Gpuer: &gpuer.Gpuer{}}).CreateDeviceBuffer(8)
		assert.ErrorContains(t, err, "uninitialized")
		assert.Nil(t, buf)
	})
	t.Run("propagates alloc error", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		wantErr := errors.New("oom")
		drv.EXPECT().Alloc(int64(8)).Return(nil, wantErr).Once()
		bmr := &BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv}}
		_, err := bmr.CreateDeviceBuffer(8)
		assert.ErrorIs(t, err, wantErr)
	})
}

func TestNewModelLoader(t *testing.T) {
	bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
	require.NoError(t, err)
	defer bmr.Close()

	t.Run("keeps the base and a gguf reader", func(t *testing.T) {
		rd := &gguf.Reader{}
		wm := NewModelLoader(bmr, rd, nil)
		require.NotNil(t, wm)
		assert.Same(t, bmr, wm.Base)
		assert.Same(t, rd, wm.Reader)
		assert.NotNil(t, wm.Provider)
		assert.NotNil(t, wm.Resolver, "resolver is created when none is passed")
	})
	t.Run("keeps a passed resolver", func(t *testing.T) {
		res := resolver.NewResolver(&memoryTensorProvider{})
		wm := NewModelLoader(bmr, &gguf.Reader{}, res)
		assert.Same(t, res, wm.Resolver)
	})
	t.Run("nil reader gives a nil provider and a clean error", func(t *testing.T) {
		wm := NewModelLoader(bmr, nil, nil)
		assert.Nil(t, wm.Provider)
		assert.Nil(t, wm.Reader)
		_, err := wm.GetTensor("x")
		assert.ErrorContains(t, err, "provider is nil")
	})
}

func TestNewModelLoaderWithProvider(t *testing.T) {
	bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
	require.NoError(t, err)
	defer bmr.Close()

	t.Run("non-gguf provider leaves Reader nil", func(t *testing.T) {
		prov := &memoryTensorProvider{}
		wm := NewModelLoaderWithProvider(bmr, prov, nil)
		require.NotNil(t, wm)
		assert.Nil(t, wm.Reader)
		assert.Same(t, prov, wm.Provider)
		assert.NotNil(t, wm.Resolver)
	})
	t.Run("nil provider and nil resolver", func(t *testing.T) {
		wm := NewModelLoaderWithProvider(bmr, nil, nil)
		require.NotNil(t, wm)
		assert.Nil(t, wm.Provider)
		assert.Nil(t, wm.Resolver)
		_, err := wm.GetTensor("x")
		assert.ErrorContains(t, err, "provider is nil")
	})
	t.Run("keeps the passed resolver", func(t *testing.T) {
		prov := &memoryTensorProvider{}
		res := resolver.NewResolver(prov)
		wm := NewModelLoaderWithProvider(bmr, prov, res)
		assert.Same(t, res, wm.Resolver)
	})
}

func TestNewWeightManager(t *testing.T) {
	bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
	require.NoError(t, err)
	defer bmr.Close()

	rd := &gguf.Reader{}
	wm := NewWeightManager(bmr, rd, nil)
	require.NotNil(t, wm)
	assert.Same(t, bmr, wm.Base)
	assert.Same(t, rd, wm.Reader)
}

func TestNewWeightManagerWithProvider(t *testing.T) {
	bmr, err := NewBaseModelRunner(gpuer.PLATFORM_CPU, OFFLOAD_RAM, false)
	require.NoError(t, err)
	defer bmr.Close()

	prov := &memoryTensorProvider{}
	wm := NewWeightManagerWithProvider(bmr, prov, nil)
	require.NotNil(t, wm)
	assert.Same(t, prov, wm.Provider)
	assert.NotNil(t, wm.Resolver)
}

func TestModelLoader_getDriver(t *testing.T) {
	t.Run("returns the base driver", func(t *testing.T) {
		wm := newLoader(t, nil)
		assert.Same(t, wm.Base.Gpuer.Driver, wm.getDriver())
	})
	t.Run("nil receiver, base or gpuer give nil", func(t *testing.T) {
		var nilWM *ModelLoader
		assert.Nil(t, nilWM.getDriver())
		assert.Nil(t, (&ModelLoader{}).getDriver())
		assert.Nil(t, (&ModelLoader{Base: &BaseModelRunner{}}).getDriver())
	})
}

func TestModelLoader_getProvider(t *testing.T) {
	t.Run("prefers Provider", func(t *testing.T) {
		prov := &memoryTensorProvider{}
		wm := &ModelLoader{Provider: prov, Reader: &gguf.Reader{}}
		assert.Same(t, prov, wm.getProvider())
	})
	t.Run("falls back to Reader", func(t *testing.T) {
		rd := &gguf.Reader{}
		wm := &ModelLoader{Reader: rd}
		assert.Same(t, rd, wm.getProvider())
	})
	t.Run("nothing set gives nil", func(t *testing.T) {
		assert.Nil(t, (&ModelLoader{}).getProvider())
	})
}

func TestModelLoader_GetTensor(t *testing.T) {
	t.Run("alias resolved through resolver", func(t *testing.T) {
		wm := newLoader(t, spatialTensors())
		got, err := wm.GetTensor("conv_in.weight")
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3, 4}, got)
	})
	t.Run("direct name", func(t *testing.T) {
		wm := newLoader(t, spatialTensors())
		got, err := wm.GetTensor("conv1.bias")
		require.NoError(t, err)
		assert.Equal(t, []float32{0.5}, got)
	})
	t.Run("missing tensor errors", func(t *testing.T) {
		wm := newLoader(t, spatialTensors())
		got, err := wm.GetTensor("nonexistent_weight")
		assert.ErrorContains(t, err, "not found")
		assert.Nil(t, got)
	})
	t.Run("empty tensor counts as missing", func(t *testing.T) {
		wm := newLoader(t, map[string][]float32{"empty": {}})
		_, err := wm.GetTensor("empty")
		assert.Error(t, err)
	})
	t.Run("nil loader", func(t *testing.T) {
		var wm *ModelLoader
		_, err := wm.GetTensor("x")
		assert.ErrorContains(t, err, "ModelLoader is nil")
	})
	t.Run("nil provider", func(t *testing.T) {
		_, err := (&ModelLoader{cpuTensors: map[string][]float32{}}).GetTensor("x")
		assert.ErrorContains(t, err, "provider is nil")
	})
	t.Run("result is cached", func(t *testing.T) {
		prov := &memoryTensorProvider{tensors: map[string][]float32{"w": {1}}}
		wm := &ModelLoader{Provider: prov, cpuTensors: map[string][]float32{}}
		first, err := wm.GetTensor("w")
		require.NoError(t, err)
		delete(prov.tensors, "w")
		second, err := wm.GetTensor("w")
		require.NoError(t, err)
		assert.Equal(t, first, second)
	})
	t.Run("resolver is created lazily", func(t *testing.T) {
		prov := &memoryTensorProvider{tensors: map[string][]float32{"w": {1}}}
		wm := &ModelLoader{Provider: prov, cpuTensors: map[string][]float32{}}
		_, err := wm.GetTensor("w")
		require.NoError(t, err)
		assert.NotNil(t, wm.Resolver)
	})

	t.Run("prefix candidate fallbacks", func(t *testing.T) {
		wm := newLoader(t, map[string][]float32{
			"model.diffusion_model.out.2.weight":                {1, 2},
			"model.diffusion_model.out.2.bias":                  {0.1},
			"first_stage_model.decoder.norm1.weight":            {3, 3},
			"first_stage_model.decoder.conv1.weight":            {4, 4},
			"first_stage_model.decoder.norm2.weight":            {5, 5},
			"first_stage_model.decoder.conv2.weight":            {6, 6},
			"first_stage_model.decoder.nin_shortcut":            {7, 7},
			"first_stage_model.decoder.block.0":                 {8, 8},
			"first_stage_model.decoder.block_1":                 {9, 9},
			"cond_stage_model.transformer.text_model.token_emb": {10, 10},
			"model.diffusion_model.mid.weight":                  {11},
		})
		tests := []struct {
			name string
			want []float32
		}{
			{"conv_out.weight", []float32{1, 2}},
			{"conv_out.bias", []float32{0.1}},
			{"first_stage_model.decoder.in_layers.0.weight", []float32{3, 3}},
			{"first_stage_model.decoder.in_layers.2.weight", []float32{4, 4}},
			{"decoder.out_layers.0.weight", []float32{5, 5}},
			{"decoder.out_layers.3.weight", []float32{6, 6}},
			{"decoder.skip_connection", []float32{7, 7}},
			{"decoder.block_0", []float32{8, 8}},
			{"decoder.block.1", []float32{9, 9}},
			{"token_emb", []float32{10, 10}},
			{"diffusion_model.mid.weight", []float32{11}},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				got, err := wm.GetTensor(tt.name)
				require.NoError(t, err)
				assert.Equal(t, tt.want, got)
			})
		}
	})

	t.Run("diffusion prefix conv_in maps to input block", func(t *testing.T) {
		wm := newLoader(t, map[string][]float32{
			"input_blocks.0.0.weight": {1},
			"input_blocks.0.0.bias":   {2},
		})
		w, err := wm.GetTensor("model.diffusion_model.conv_in.weight")
		require.NoError(t, err)
		assert.Equal(t, []float32{1}, w)
		b, err := wm.GetTensor("diffusion_model.conv_in.bias")
		require.NoError(t, err)
		assert.Equal(t, []float32{2}, b)
	})
}

func TestModelLoader_HasWeight(t *testing.T) {
	t.Run("lazy mode answers from the tensor directory without reading data", func(t *testing.T) {
		wm, prov := lazyFixture(t)
		assert.True(t, wm.HasWeight("w"))
		assert.Zero(t, prov.reads)
	})
	wm := newLoader(t, spatialTensors())
	t.Run("existing, alias and missing", func(t *testing.T) {
		assert.True(t, wm.HasWeight("conv1.weight"))
		assert.True(t, wm.HasWeight("conv_in.weight"))
		assert.False(t, wm.HasWeight("nonexistent_weight"))
	})
	t.Run("nil loader", func(t *testing.T) {
		var nilWM *ModelLoader
		assert.False(t, nilWM.HasWeight("x"))
	})
}

func TestModelLoader_GetGPUWeight(t *testing.T) {
	t.Run("lazy mode returns a handle that uploads nothing", func(t *testing.T) {
		wm, prov := lazyFixture(t)
		p := wm.GetGPUWeight("w")
		require.NotNil(t, p)
		assert.IsType(t, &LazyWeight{}, p)
		assert.Zero(t, prov.reads)
		assert.Empty(t, wm.gpuWeights)
	})
	t.Run("lazy mode falls back to a resident upload without a shape", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		p := wm.GetGPUWeight("nodims")
		require.NotNil(t, p)
		assert.NotEqual(t, uintptr(0), p.RawPointer())
	})
	t.Run("uploads the tensor bytes and caches the pointer", func(t *testing.T) {
		wm := newLoader(t, spatialTensors())
		ptr := wm.GetGPUWeight("conv1.weight")
		require.NotNil(t, ptr)
		assert.Equal(t, int64(8), ptr.Size())
		raw := make([]byte, 8)
		require.NoError(t, wm.Base.Gpuer.Driver.MemcpyD2H(raw, ptr))
		assert.Equal(t, []float32{1, 1}, BytesToFloat32(raw))
		assert.Equal(t, ptr, wm.GetGPUWeight("conv1.weight"))
	})
	t.Run("missing weight gives nil", func(t *testing.T) {
		assert.Nil(t, newLoader(t, spatialTensors()).GetGPUWeight("nope"))
	})
	t.Run("nil loader gives nil", func(t *testing.T) {
		var wm *ModelLoader
		assert.Nil(t, wm.GetGPUWeight("x"))
	})
	t.Run("no driver gives nil", func(t *testing.T) {
		wm := NewModelLoaderWithProvider(nil, &memoryTensorProvider{tensors: map[string][]float32{"w": {1}}}, nil)
		assert.Nil(t, wm.GetGPUWeight("w"))
	})
	t.Run("alloc failure panics", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(int64(4)).Return(nil, errors.New("oom")).Once()
		base := &BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv}}
		wm := NewModelLoaderWithProvider(base, &memoryTensorProvider{tensors: map[string][]float32{"w": {1}}}, nil)
		assert.PanicsWithValue(t, "CRITICAL: VRAM allocation failed for weight tensor \"w\" (4 bytes): oom", func() { wm.GetGPUWeight("w") })
	})
	t.Run("upload failure frees the buffer and panics", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		ptr := bmocks.NewMockDevicePtr(t)
		drv.EXPECT().Alloc(int64(4)).Return(ptr, nil).Once()
		drv.EXPECT().MemcpyH2D(ptr, mock.Anything).Return(errors.New("bus error")).Once()
		drv.EXPECT().Free(ptr).Return(nil).Once()
		base := &BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv}}
		wm := NewModelLoaderWithProvider(base, &memoryTensorProvider{tensors: map[string][]float32{"w": {1}}}, nil)
		assert.Panics(t, func() { wm.GetGPUWeight("w") })
	})
}

func TestModelLoader_GetOptionalGPUWeight(t *testing.T) {
	wm := newLoader(t, spatialTensors())
	t.Run("present", func(t *testing.T) {
		assert.NotNil(t, wm.GetOptionalGPUWeight("conv1.weight"))
	})
	t.Run("absent gives nil", func(t *testing.T) {
		assert.Nil(t, wm.GetOptionalGPUWeight("nonexistent_key"))
	})
	t.Run("nil loader gives nil", func(t *testing.T) {
		var nilWM *ModelLoader
		assert.Nil(t, nilWM.GetOptionalGPUWeight("x"))
	})
}

func TestModelLoader_ResolveConv2D(t *testing.T) {
	wm := newLoader(t, spatialTensors())
	t.Run("weight and bias", func(t *testing.T) {
		w, b := wm.ResolveConv2D("conv1")
		assert.NotNil(t, w)
		assert.NotNil(t, b)
	})
	t.Run("missing bias is nil", func(t *testing.T) {
		w, b := wm.ResolveConv2D("attn.to_q")
		assert.NotNil(t, w)
		assert.Nil(t, b)
	})
	t.Run("missing weight is nil", func(t *testing.T) {
		w, _ := wm.ResolveConv2D("absent")
		assert.Nil(t, w)
	})
}

func TestModelLoader_ResolveOptionalConv2D(t *testing.T) {
	wm := newLoader(t, spatialTensors())
	t.Run("both present", func(t *testing.T) {
		w, b := wm.ResolveOptionalConv2D("conv1")
		assert.NotNil(t, w)
		assert.NotNil(t, b)
	})
	t.Run("both absent", func(t *testing.T) {
		w, b := wm.ResolveOptionalConv2D("absent")
		assert.Nil(t, w)
		assert.Nil(t, b)
	})
}

func TestModelLoader_ResolveNorm(t *testing.T) {
	wm := newLoader(t, spatialTensors())
	w, b := wm.ResolveNorm("norm1")
	assert.NotNil(t, w)
	assert.NotNil(t, b)
	w2, b2 := wm.ResolveConv2D("norm1")
	assert.Equal(t, w2, w)
	assert.Equal(t, b2, b)
}

func TestModelLoader_ResolveOptionalNorm(t *testing.T) {
	wm := newLoader(t, spatialTensors())
	t.Run("present", func(t *testing.T) {
		w, b := wm.ResolveOptionalNorm("norm1")
		assert.NotNil(t, w)
		assert.NotNil(t, b)
	})
	t.Run("absent", func(t *testing.T) {
		w, b := wm.ResolveOptionalNorm("absent")
		assert.Nil(t, w)
		assert.Nil(t, b)
	})
}

func TestModelLoader_ResolveLinear(t *testing.T) {
	wm := newLoader(t, spatialTensors())
	w, b := wm.ResolveLinear("linear1")
	assert.NotNil(t, w)
	assert.NotNil(t, b)
}

func TestModelLoader_ResolveOptionalLinear(t *testing.T) {
	wm := newLoader(t, spatialTensors())
	t.Run("present", func(t *testing.T) {
		w, b := wm.ResolveOptionalLinear("linear1")
		assert.NotNil(t, w)
		assert.NotNil(t, b)
	})
	t.Run("absent", func(t *testing.T) {
		w, b := wm.ResolveOptionalLinear("absent")
		assert.Nil(t, w)
		assert.Nil(t, b)
	})
}

func TestModelLoader_ResolveSelfAttention(t *testing.T) {
	t.Run("to_out.0 layout", func(t *testing.T) {
		w := newLoader(t, spatialTensors()).ResolveSelfAttention("attn")
		assert.NotNil(t, w.QueryWeight)
		assert.NotNil(t, w.KeyWeight)
		assert.NotNil(t, w.ValueWeight)
		assert.NotNil(t, w.OutWeight)
		assert.Nil(t, w.QueryBias)
	})
	t.Run("to_out fallback layout", func(t *testing.T) {
		w := newLoader(t, map[string][]float32{"a.to_out.weight": {1}, "a.to_out.bias": {2}}).ResolveSelfAttention("a")
		assert.NotNil(t, w.OutWeight)
		assert.NotNil(t, w.OutBias)
		assert.Nil(t, w.QueryWeight)
	})
	t.Run("nil loader gives zero value", func(t *testing.T) {
		var wm *ModelLoader
		assert.Equal(t, model.SelfAttentionWeights{}, wm.ResolveSelfAttention("a"))
	})
}

func TestModelLoader_ResolveCrossAttention(t *testing.T) {
	t.Run("to_out.0 layout", func(t *testing.T) {
		w := newLoader(t, spatialTensors()).ResolveCrossAttention("attn")
		assert.NotNil(t, w.QueryWeight)
		assert.NotNil(t, w.KeyWeight)
		assert.NotNil(t, w.ValueWeight)
		assert.NotNil(t, w.OutWeight)
	})
	t.Run("to_out fallback layout", func(t *testing.T) {
		w := newLoader(t, map[string][]float32{"a.to_out.weight": {1}}).ResolveCrossAttention("a")
		assert.NotNil(t, w.OutWeight)
	})
	t.Run("nil loader gives zero value", func(t *testing.T) {
		var wm *ModelLoader
		assert.Equal(t, model.CrossAttentionWeights{}, wm.ResolveCrossAttention("a"))
	})
}

func TestModelLoader_ResolveResNet2D(t *testing.T) {
	t.Run("required layers", func(t *testing.T) {
		w := newLoader(t, spatialTensors()).ResolveResNet2D("resnet")
		assert.NotNil(t, w.InNormWeight)
		assert.NotNil(t, w.InConvWeight)
		assert.NotNil(t, w.OutNormWeight)
		assert.NotNil(t, w.OutConvWeight)
		assert.Nil(t, w.EmbProjWeight)
		assert.Nil(t, w.SkipConvWeight)
	})
	t.Run("skip connection variants", func(t *testing.T) {
		for _, name := range []string{"skip_connection", "nin_shortcut", "conv_shortcut"} {
			t.Run(name, func(t *testing.T) {
				ts := spatialTensors()
				ts["resnet."+name+".weight"] = []float32{1}
				w := newLoader(t, ts).ResolveResNet2D("resnet")
				assert.NotNil(t, w.SkipConvWeight)
			})
		}
	})
	t.Run("nil loader gives zero value", func(t *testing.T) {
		var wm *ModelLoader
		assert.Equal(t, model.ResNet2DWeights{}, wm.ResolveResNet2D("r"))
	})
}

func TestModelLoader_ResolveSpatialTransformer(t *testing.T) {
	t.Run("full set", func(t *testing.T) {
		st := newLoader(t, spatialTensors()).ResolveSpatialTransformer("spatial")
		assert.NotNil(t, st.NormWeight)
		assert.NotNil(t, st.ProjInWeight)
		assert.NotNil(t, st.Norm1Weight)
		assert.NotNil(t, st.Attn1.QueryWeight)
		assert.NotNil(t, st.Norm2Weight)
		assert.NotNil(t, st.Attn2.KeyWeight)
		assert.NotNil(t, st.Norm3Weight)
		assert.NotNil(t, st.FFProjWeight)
		assert.NotNil(t, st.FFOutWeight)
		assert.NotNil(t, st.ProjOutWeight)
	})
	t.Run("InnerDim derived from proj_in bias size", func(t *testing.T) {
		st := newLoader(t, spatialTensors()).ResolveSpatialTransformer("spatial")
		assert.Equal(t, 3, st.InnerDim)
	})
	t.Run("InnerDim zero without proj_in bias", func(t *testing.T) {
		st := newLoader(t, map[string][]float32{"s.norm.weight": {1}}).ResolveSpatialTransformer("s")
		assert.Equal(t, 0, st.InnerDim)
	})
	t.Run("nil loader gives zero value", func(t *testing.T) {
		var wm *ModelLoader
		assert.Equal(t, model.SpatialTransformerWeights{}, wm.ResolveSpatialTransformer("s"))
	})
	t.Run("deeper transformers resolve every extra block", func(t *testing.T) {
		tensors := spatialTensors()
		for _, k := range []string{"1", "2"} {
			tensors["spatial.transformer_blocks."+k+".attn1.to_q.weight"] = []float32{1, 1}
			tensors["spatial.transformer_blocks."+k+".norm3.weight"] = []float32{1, 1}
		}
		st := newLoader(t, tensors).ResolveSpatialTransformer("spatial")
		require.Len(t, st.ExtraBlocks, 2)
		assert.NotNil(t, st.ExtraBlocks[1].Attn1.QueryWeight)
		assert.NotNil(t, st.ExtraBlocks[0].Norm3Weight)
	})
	t.Run("a single block has no extras", func(t *testing.T) {
		assert.Empty(t, newLoader(t, spatialTensors()).ResolveSpatialTransformer("spatial").ExtraBlocks)
	})
}

func TestModelLoader_GetEagerGPUWeight(t *testing.T) {
	t.Run("uploads a resident buffer even in lazy mode", func(t *testing.T) {
		wm, prov := lazyFixture(t)
		p := wm.GetEagerGPUWeight("w")
		require.NotNil(t, p)
		assert.Equal(t, int64(24), p.Size())
		assert.NotEqual(t, uintptr(0), p.RawPointer())
		assert.Positive(t, prov.reads)
	})
	t.Run("absent tensor and nil loader", func(t *testing.T) {
		wm, _ := lazyFixture(t)
		assert.Nil(t, wm.GetEagerGPUWeight("nope"))
		var nilWM *ModelLoader
		assert.Nil(t, nilWM.GetEagerGPUWeight("w"))
	})
}

func TestModelLoader_resolveTransformerBlock(t *testing.T) {
	wm := newLoader(t, map[string][]float32{
		"b.norm1.weight": {1}, "b.attn1.to_q.weight": {1}, "b.attn1.to_out.0.weight": {1},
		"b.norm2.weight": {1}, "b.attn2.to_k.weight": {1}, "b.norm3.weight": {1},
		"b.ff.net.0.proj.weight": {1}, "b.ff.net.2.weight": {1},
	})
	b := wm.resolveTransformerBlock("b")
	assert.NotNil(t, b.Norm1Weight)
	assert.NotNil(t, b.Attn1.QueryWeight)
	assert.NotNil(t, b.Attn1.OutWeight)
	assert.NotNil(t, b.Norm2Weight)
	assert.NotNil(t, b.Attn2.KeyWeight)
	assert.NotNil(t, b.Norm3Weight)
	assert.NotNil(t, b.FFN.GateWeight)
	assert.NotNil(t, b.FFN.DownWeight)
	assert.Nil(t, b.Attn2.QueryWeight)
}

func TestModelLoader_Close(t *testing.T) {
	t.Run("frees uploaded weights and clears caches", func(t *testing.T) {
		wm := newLoader(t, spatialTensors())
		require.NotNil(t, wm.GetGPUWeight("conv1.weight"))
		wm.Close()
		assert.Empty(t, wm.gpuWeights)
		assert.Empty(t, wm.cpuTensors)
		wm.Close()
	})
	t.Run("frees each pointer on the driver", func(t *testing.T) {
		drv := bmocks.NewMockGPUDriver(t)
		ptr := bmocks.NewMockDevicePtr(t)
		drv.EXPECT().Free(ptr).Return(nil).Once()
		wm := &ModelLoader{
			Base:       &BaseModelRunner{Gpuer: &gpuer.Gpuer{Driver: drv}},
			gpuWeights: map[string]backend.DevicePtr{"a": ptr, "nil": nil},
			cpuTensors: map[string][]float32{"a": {1}},
		}
		wm.Close()
		assert.Empty(t, wm.gpuWeights)
	})
	t.Run("nil loader and missing driver are safe", func(t *testing.T) {
		var nilWM *ModelLoader
		assert.NotPanics(t, nilWM.Close)
		wm := &ModelLoader{gpuWeights: map[string]backend.DevicePtr{"a": bmocks.NewMockDevicePtr(t)}}
		assert.NotPanics(t, wm.Close)
		assert.Empty(t, wm.gpuWeights)
	})
}

func TestModelLoader_Free(t *testing.T) {
	wm := newLoader(t, spatialTensors())
	require.NotNil(t, wm.GetGPUWeight("conv1.weight"))
	wm.Free()
	assert.Empty(t, wm.gpuWeights)
	var nilWM *ModelLoader
	assert.NotPanics(t, nilWM.Free)
}
