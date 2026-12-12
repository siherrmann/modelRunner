package diffusion

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockTensorProvider is a tiny in-memory core.TensorFloat32Provider.
type mockTensorProvider struct {
	names   []string
	tensors map[string][]float32
}

func (m *mockTensorProvider) TensorNames() []string { return m.names }

func (m *mockTensorProvider) HasTensor(name string) bool {
	_, ok := m.tensors[name]
	return ok
}

func (m *mockTensorProvider) GetTensorFloat32(name string) ([]float32, error) {
	return m.tensors[name], nil
}

func newMockProvider(tensors map[string][]float32) *mockTensorProvider {
	p := &mockTensorProvider{tensors: tensors}
	for n := range tensors {
		p.names = append(p.names, n)
	}
	return p
}

func loraProvider() *mockTensorProvider {
	return &mockTensorProvider{
		names: []string{
			"unet.attn1.to_q.lora_down.weight",
			"unet.attn1.to_q.lora_up.weight",
		},
		tensors: map[string][]float32{
			"unet.attn1.to_q.lora_down.weight": {1, 0, 0, 1, 0, 1, 1, 0},
			"unet.attn1.to_q.lora_up.weight":   {1, 0, 0, 1, 1, 0, 0, 1},
		},
	}
}

// Tensor names of the tiny SD-shaped model the Apply tests adapt.
const (
	loraTestLinear = "input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight" // 4 x 6
	loraTestConv   = "input_blocks.1.0.in_layers.2.weight"                     // 4 x 2 x 3 x 3
	loraTestProj   = "input_blocks.1.1.proj_in.weight"                         // 4 x 4 x 1 x 1
	loraTestCLIP   = "cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight"
)

// loraTestModel is a CPU-backed UNet runner and CLIP encoder over tiny weights.
func loraTestModel(t *testing.T) (*UNetDenoisingRunner, *CLIPTextEncoder, map[string][]float32) {
	t.Helper()
	weights := map[string][]float32{
		loraTestLinear: seq(24, -1, 0.1),
		loraTestConv:   seq(72, 0.5, -0.03),
		loraTestProj:   seq(16, 0.2, 0.05),
		loraTestCLIP:   seq(16, -0.4, 0.07),
	}
	bmr := newCPUBase(t)
	prov := newMockProvider(weights)
	return NewUNetDenoisingRunnerWithProvider(bmr, prov), NewCLIPTextEncoderWithProvider(bmr, prov), weights
}

// refLoRAMerge is the float64 reference of W + scale * (up x down).
func refLoRAMerge(base, down, up []float32, rank, in, out int, scale float64) []float64 {
	res := make([]float64, len(base))
	for o := 0; o < out; o++ {
		for i := 0; i < in; i++ {
			var s float64
			for r := 0; r < rank; r++ {
				s += float64(up[o*rank+r]) * float64(down[r*in+i])
			}
			res[o*in+i] = float64(base[o*in+i]) + scale*s
		}
	}
	return res
}

func assertCloseF64(t *testing.T, want []float64, got []float32, msg string) {
	t.Helper()
	require.Len(t, got, len(want), msg)
	for i := range want {
		assert.InDeltaf(t, want[i], float64(got[i]), 1e-5, "%s: element %d", msg, i)
	}
}

func TestNewLoRAManager(t *testing.T) {
	mgr := NewLoRAManager(4.0, 0.5)
	require.NotNil(t, mgr)
	assert.NotNil(t, mgr.Layers)
	assert.Empty(t, mgr.Layers)
	assert.Equal(t, float32(4.0), mgr.Alpha)
	assert.Equal(t, float32(0.5), mgr.Multiplier)
	assert.False(t, mgr.Applied())
}

func TestLoRAManager_LoadFromProvider(t *testing.T) {
	t.Run("nil and empty providers are rejected", func(t *testing.T) {
		mgr := NewLoRAManager(4, 1)
		assert.Error(t, mgr.LoadFromProvider(nil))
		assert.Error(t, mgr.LoadFromProvider(&mockTensorProvider{}))
	})

	t.Run("down/up pairs become layers keyed by the base name", func(t *testing.T) {
		mgr := NewLoRAManager(4, 1)
		require.NoError(t, mgr.LoadFromProvider(loraProvider()))
		require.Contains(t, mgr.Layers, "unet.attn1.to_q")
		layer := mgr.Layers["unet.attn1.to_q"]
		assert.Equal(t, 0, layer.Rank, "without shapes the rank is derived from the tensor sizes when applying")
		assert.Equal(t, float32(4), layer.Alpha)
		assert.Len(t, layer.DownWeights, 8)
		assert.Len(t, layer.UpWeights, 8)
	})

	t.Run("lora_a / lora_b naming is accepted", func(t *testing.T) {
		p := &mockTensorProvider{
			names: []string{"blk.lora_a.weight", "blk.lora_b.weight"},
			tensors: map[string][]float32{
				"blk.lora_a.weight": {1, 2},
				"blk.lora_b.weight": {3, 4},
			},
		}
		mgr := NewLoRAManager(2, 1)
		require.NoError(t, mgr.LoadFromProvider(p))
		require.Contains(t, mgr.Layers, "blk")
		assert.Equal(t, 0, mgr.Layers["blk"].Rank, "alpha is not the rank")
	})

	t.Run("an unpaired down tensor produces no layer", func(t *testing.T) {
		p := &mockTensorProvider{
			names:   []string{"x.lora_down.weight"},
			tensors: map[string][]float32{"x.lora_down.weight": {1}},
		}
		mgr := NewLoRAManager(4, 1)
		require.NoError(t, mgr.LoadFromProvider(p))
		assert.Empty(t, mgr.Layers)
	})

	t.Run("zero alpha does not invent a rank", func(t *testing.T) {
		mgr := NewLoRAManager(0, 1)
		require.NoError(t, mgr.LoadFromProvider(loraProvider()))
		assert.Equal(t, 0, mgr.Layers["unet.attn1.to_q"].Rank)
	})

	t.Run("kohya names are canonicalized and the alpha tensor overrides the default", func(t *testing.T) {
		base := "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q"
		p := newMockProvider(map[string][]float32{
			base + ".lora_down.weight": {1, 2, 3, 4, 5, 6},
			base + ".lora_up.weight":   {1, 2},
			base + ".alpha":            {8},
			"unrelated.weight":         {9},
		})
		mgr := NewLoRAManager(2, 1)
		require.NoError(t, mgr.LoadFromProvider(p))
		require.Contains(t, mgr.Layers, "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q")
		assert.Equal(t, float32(8), mgr.Layers["unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"].Alpha)
		assert.Len(t, mgr.Layers, 1)
	})

	t.Run("tensor shapes of a safetensors file give the rank and dimensions", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "lora.safetensors")
		writeSafetensorsF32(t, path, map[string]stTensor{
			"unet.conv_in.lora_A.weight": {Shape: []int64{2, 3, 3, 3}, Vals: seq(54, 0, 1)},
			"unet.conv_in.lora_B.weight": {Shape: []int64{5, 2, 1, 1}, Vals: seq(10, 0, 1)},
		})
		mgr := NewLoRAManager(0, 1)
		require.NoError(t, mgr.LoadLoRAFile(path))
		layer := mgr.Layers["unet.conv_in"]
		require.NotNil(t, layer)
		assert.Equal(t, 2, layer.Rank)
		assert.Equal(t, 27, layer.DimIn)
		assert.Equal(t, 5, layer.DimOut)
	})

	t.Run("down and up with different ranks are rejected by name", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "bad.safetensors")
		writeSafetensorsF32(t, path, map[string]stTensor{
			"unet.conv_in.lora_A.weight": {Shape: []int64{2, 4}, Vals: seq(8, 0, 1)},
			"unet.conv_in.lora_B.weight": {Shape: []int64{5, 3}, Vals: seq(15, 0, 1)},
		})
		mgr := NewLoRAManager(0, 1)
		err := mgr.LoadLoRAFile(path)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unet.conv_in")
		assert.Contains(t, err.Error(), "rank")
	})
}

func TestLoRAManager_LoadFromGGUF(t *testing.T) {
	t.Run("a GGUF with lora tensors populates layers", func(t *testing.T) {
		reader := parseTinyGGUF(t, map[string][]float32{
			"a.lora_down.weight": {1, 2, 3, 4},
			"a.lora_up.weight":   {5, 6, 7, 8},
		})
		mgr := NewLoRAManager(2, 1)
		require.NoError(t, mgr.LoadFromGGUF(reader))
		assert.Contains(t, mgr.Layers, "a")
	})

	t.Run("a GGUF without tensors is rejected", func(t *testing.T) {
		reader := parseTinyGGUF(t, map[string][]float32{})
		mgr := NewLoRAManager(2, 1)
		assert.Error(t, mgr.LoadFromGGUF(reader))
	})
}

func TestLoRAManager_LoadLoRAFile(t *testing.T) {
	t.Run("missing files fail for both formats", func(t *testing.T) {
		mgr := NewLoRAManager(4, 1)
		assert.ErrorContains(t, mgr.LoadLoRAFile("non_existent_lora.safetensors"), "Safetensors")
		assert.ErrorContains(t, mgr.LoadLoRAFile("non_existent_lora.gguf"), "GGUF")
	})

	t.Run("a GGUF file on disk is loaded", func(t *testing.T) {
		data := buildTinyGGUF(t, map[string][]float32{
			"l.lora_down.weight": {1, 2, 3, 4},
			"l.lora_up.weight":   {5, 6, 7, 8},
		})
		path := filepath.Join(t.TempDir(), "lora.gguf")
		require.NoError(t, os.WriteFile(path, data, 0o600))

		mgr := NewLoRAManager(2, 1)
		require.NoError(t, mgr.LoadLoRAFile(path))
		assert.Contains(t, mgr.Layers, "l")
	})

	t.Run("a corrupt GGUF file is rejected", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "bad.gguf")
		require.NoError(t, os.WriteFile(path, []byte("not a gguf"), 0o600))
		mgr := NewLoRAManager(2, 1)
		assert.Error(t, mgr.LoadLoRAFile(path))
	})

	t.Run("a safetensors file with kohya names, alpha and f32 scalars is loaded", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "lora.safetensors")
		base := "lora_unet_down_blocks_0_resnets_0_conv1"
		writeSafetensorsF32(t, path, map[string]stTensor{
			base + ".lora_down.weight": {Shape: []int64{1, 2, 3, 3}, Vals: seq(18, 0, 1)},
			base + ".lora_up.weight":   {Shape: []int64{4, 1, 1, 1}, Vals: seq(4, 1, 1)},
			base + ".alpha":            {Shape: []int64{}, Vals: []float32{1}},
		})
		mgr := NewLoRAManager(0, 1)
		require.NoError(t, mgr.LoadLoRAFile(path))
		layer := mgr.Layers["unet.down_blocks.0.resnets.0.conv1"]
		require.NotNil(t, layer)
		assert.Equal(t, float32(1), layer.Alpha)
		assert.Equal(t, 1, layer.Rank)
	})
}

func Test_loraScale(t *testing.T) {
	assert.Equal(t, float32(1), loraScale(0, 8, 1), "no alpha: scale 1")
	assert.Equal(t, float32(0.5), loraScale(4, 8, 1), "alpha/rank")
	assert.Equal(t, float32(1.5), loraScale(4, 8, 3), "times the multiplier")
	assert.Equal(t, float32(0), loraScale(4, 8, 0), "multiplier 0 disables")
	assert.Equal(t, float32(2), loraScale(4, 0, 2), "an unknown rank falls back to scale 1 x multiplier")
}

func TestLoRAManager_plan(t *testing.T) {
	unet, clip, _ := loraTestModel(t)

	t.Run("layers resolve to their targets with shapes and scale", func(t *testing.T) {
		mgr := NewLoRAManager(4, 0.5)
		mgr.Layers["unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"] = &LoRALayer{
			DownWeights: seq(12, 0, 1), UpWeights: seq(8, 0, 1), Alpha: 4,
		}
		plans, err := mgr.plan(unet, clip)
		require.NoError(t, err)
		require.Len(t, plans, 1)
		assert.Equal(t, loraTestLinear, plans[0].name)
		assert.Equal(t, 2, plans[0].rank)
		assert.Equal(t, 6, plans[0].dimIn)
		assert.Equal(t, 4, plans[0].dimOut)
		assert.Equal(t, float32(1), plans[0].scale, "alpha 4 / rank 2 x 0.5")
	})

	t.Run("an unmappable module is rejected by name", func(t *testing.T) {
		mgr := NewLoRAManager(0, 1)
		mgr.Layers["weird"] = &LoRALayer{DownWeights: []float32{1}, UpWeights: []float32{1}}
		_, err := mgr.plan(unet, clip)
		assert.ErrorContains(t, err, `"weird"`)
	})

	t.Run("a target that is not in the model is rejected by tensor name", func(t *testing.T) {
		mgr := NewLoRAManager(0, 1)
		mgr.Layers["unet.down_blocks.2.resnets.0.conv1"] = &LoRALayer{DownWeights: []float32{1}, UpWeights: []float32{1}}
		_, err := mgr.plan(unet, clip)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "input_blocks.7.0.in_layers.2.weight")
		assert.Contains(t, err.Error(), "another architecture")
	})

	t.Run("sizes that do not fit the target are rejected", func(t *testing.T) {
		mgr := NewLoRAManager(0, 1)
		mgr.Layers["unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"] = &LoRALayer{
			DownWeights: seq(7, 0, 1), UpWeights: seq(8, 0, 1),
		}
		_, err := mgr.plan(unet, clip)
		require.Error(t, err)
		assert.Contains(t, err.Error(), loraTestLinear)

		mgr.Layers["unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"] = &LoRALayer{
			Rank: 2, DownWeights: seq(12, 0, 1), UpWeights: seq(6, 0, 1),
		}
		_, err = mgr.plan(unet, clip)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "does not match tensor")
	})

	t.Run("a text-encoder layer needs a CLIP encoder and a UNet layer needs a UNet", func(t *testing.T) {
		mgr := NewLoRAManager(0, 1)
		mgr.Layers["text_encoder.text_model.encoder.layers.0.self_attn.q_proj"] = &LoRALayer{DownWeights: seq(8, 0, 1), UpWeights: seq(8, 0, 1)}
		_, err := mgr.plan(unet, nil)
		assert.ErrorContains(t, err, "no CLIP encoder")

		mgr = NewLoRAManager(0, 1)
		mgr.Layers["unet.conv_in"] = &LoRALayer{DownWeights: []float32{1}, UpWeights: []float32{1}}
		_, err = mgr.plan(nil, clip)
		assert.ErrorContains(t, err, "no UNet")
	})

	t.Run("a runner without a GPU driver is rejected", func(t *testing.T) {
		mgr := NewLoRAManager(0, 1)
		mgr.Layers["unet.conv_in"] = &LoRALayer{DownWeights: []float32{1}, UpWeights: []float32{1}}
		_, err := mgr.plan(NewUNetDenoisingRunner(nil, nil), clip)
		assert.Error(t, err)
	})
}

func TestLoRAManager_Apply(t *testing.T) {
	const linearModule = "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"
	const convModule = "unet.down_blocks.0.resnets.0.conv1"
	const projModule = "unet.down_blocks.0.attentions.0.proj_in"
	const clipModule = "text_encoder.text_model.encoder.layers.0.self_attn.q_proj"

	linearDown, linearUp := seq(12, 0.1, 0.13), seq(8, -0.5, 0.21)
	convDown, convUp := seq(18, -0.2, 0.05), seq(4, 0.3, 0.4)
	projDown, projUp := seq(8, 0.5, -0.11), seq(8, 0.1, 0.17)
	clipDown, clipUp := seq(8, 0.2, 0.09), seq(8, -0.3, 0.12)

	newManager := func(alpha, mult float32) *LoRAManager {
		m := NewLoRAManager(alpha, mult)
		m.Layers[linearModule] = &LoRALayer{Name: linearModule, DownWeights: linearDown, UpWeights: linearUp, Alpha: 4}
		m.Layers[convModule] = &LoRALayer{Name: convModule, DownWeights: convDown, UpWeights: convUp, Alpha: 0}
		m.Layers[projModule] = &LoRALayer{Name: projModule, DownWeights: projDown, UpWeights: projUp, Rank: 2, Alpha: 2}
		m.Layers[clipModule] = &LoRALayer{Name: clipModule, DownWeights: clipDown, UpWeights: clipUp, Alpha: 1}
		return m
	}
	deviceWeight := func(t *testing.T, unet *UNetDenoisingRunner, name string, n int) []float32 {
		t.Helper()
		return append([]float32(nil), devRead(t, unet.Driver, unet.Weights.GetGPUWeight(name), n)...)
	}

	t.Run("every adapted weight equals W + scale x up x down (float64 reference)", func(t *testing.T) {
		unet, clip, w := loraTestModel(t)
		m := newManager(0, 0.75)
		require.NoError(t, m.Apply(unet, clip))
		assert.True(t, m.Applied())

		// linear: rank 2, alpha 4 -> scale 2 x 0.75; conv: no alpha -> 0.75; proj: alpha 2 / rank 2 -> 0.75; clip: alpha 1 / rank 2 -> 0.375
		assertCloseF64(t, refLoRAMerge(w[loraTestLinear], linearDown, linearUp, 2, 6, 4, 1.5), deviceWeight(t, unet, loraTestLinear, 24), "linear")
		assertCloseF64(t, refLoRAMerge(w[loraTestConv], convDown, convUp, 1, 18, 4, 0.75), deviceWeight(t, unet, loraTestConv, 72), "conv 3x3")
		assertCloseF64(t, refLoRAMerge(w[loraTestProj], projDown, projUp, 2, 4, 4, 0.75), deviceWeight(t, unet, loraTestProj, 16), "conv 1x1")
		assertCloseF64(t, refLoRAMerge(w[loraTestCLIP], clipDown, clipUp, 2, 4, 4, 0.375),
			append([]float32(nil), devRead(t, clip.Driver, clip.Weights.GetGPUWeight(loraTestCLIP), 16)...), "text encoder")
	})

	t.Run("applying again replaces the adapter instead of stacking it", func(t *testing.T) {
		unet, clip, w := loraTestModel(t)
		m := newManager(0, 1)
		require.NoError(t, m.Apply(unet, clip))
		m.Multiplier = 0.5
		require.NoError(t, m.Apply(unet, clip))
		assertCloseF64(t, refLoRAMerge(w[loraTestLinear], linearDown, linearUp, 2, 6, 4, 1.0), deviceWeight(t, unet, loraTestLinear, 24), "linear at the new scale")
	})

	t.Run("remove restores the original bytes exactly", func(t *testing.T) {
		unet, clip, w := loraTestModel(t)
		m := newManager(0, 1)
		require.NoError(t, m.Apply(unet, clip))
		assert.NotEqual(t, w[loraTestLinear], deviceWeight(t, unet, loraTestLinear, 24))
		require.NoError(t, m.Remove())
		assert.False(t, m.Applied())
		assert.Equal(t, w[loraTestLinear], deviceWeight(t, unet, loraTestLinear, 24))
		assert.Equal(t, w[loraTestConv], deviceWeight(t, unet, loraTestConv, 72))
		assert.Equal(t, w[loraTestCLIP], devRead(t, clip.Driver, clip.Weights.GetGPUWeight(loraTestCLIP), 16))
	})

	t.Run("multiplier 0 leaves every weight untouched", func(t *testing.T) {
		unet, clip, w := loraTestModel(t)
		m := newManager(0, 0)
		require.NoError(t, m.Apply(unet, clip))
		assert.False(t, m.Applied(), "nothing was merged")
		assert.Equal(t, w[loraTestLinear], deviceWeight(t, unet, loraTestLinear, 24))
	})

	t.Run("a failing layer leaves all weights untouched", func(t *testing.T) {
		unet, clip, w := loraTestModel(t)
		m := newManager(0, 1)
		m.Layers["unet.down_blocks.2.resnets.0.conv1"] = &LoRALayer{DownWeights: []float32{1}, UpWeights: []float32{1}}
		err := m.Apply(unet, clip)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "input_blocks.7.0.in_layers.2.weight")
		assert.False(t, m.Applied())
		assert.Equal(t, w[loraTestLinear], deviceWeight(t, unet, loraTestLinear, 24))
	})

	t.Run("an empty manager is an error", func(t *testing.T) {
		unet, clip, _ := loraTestModel(t)
		assert.ErrorContains(t, NewLoRAManager(0, 1).Apply(unet, clip), "no LoRA layers")
	})
}

func TestLoRAManager_Remove(t *testing.T) {
	t.Run("removing nothing is a no-op", func(t *testing.T) {
		assert.NoError(t, NewLoRAManager(0, 1).Remove())
	})

	t.Run("a second remove after apply is a no-op", func(t *testing.T) {
		unet, clip, w := loraTestModel(t)
		m := NewLoRAManager(0, 1)
		m.Layers["unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"] = &LoRALayer{DownWeights: seq(12, 0, 1), UpWeights: seq(8, 0, 1)}
		require.NoError(t, m.Apply(unet, clip))
		require.NoError(t, m.Remove())
		require.NoError(t, m.Remove())
		assert.Equal(t, w[loraTestLinear], devRead(t, unet.Driver, unet.Weights.GetGPUWeight(loraTestLinear), 24))
	})
}

func TestLoRAManager_Applied(t *testing.T) {
	unet, clip, _ := loraTestModel(t)
	m := NewLoRAManager(0, 1)
	assert.False(t, m.Applied())
	m.Layers["unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"] = &LoRALayer{DownWeights: seq(12, 0, 1), UpWeights: seq(8, 0, 1)}
	require.NoError(t, m.Apply(unet, clip))
	assert.True(t, m.Applied())
	require.NoError(t, m.Remove())
	assert.False(t, m.Applied())
}

func TestLoRAManager_removeLocked(t *testing.T) {
	unet, clip, w := loraTestModel(t)
	m := NewLoRAManager(0, 1)
	m.Layers["unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"] = &LoRALayer{DownWeights: seq(12, 0, 1), UpWeights: seq(8, 0, 1)}
	require.NoError(t, m.Apply(unet, clip))

	t.Run("restores the weights and clears the applied list", func(t *testing.T) {
		require.NoError(t, m.removeLocked())
		assert.Empty(t, m.applied)
		assert.Equal(t, w[loraTestLinear], devRead(t, unet.Driver, unet.Weights.GetGPUWeight(loraTestLinear), 24))
	})

	t.Run("an unreadable original is reported by tensor name", func(t *testing.T) {
		m.applied = []appliedLoRA{{wm: unet.Weights, name: "absent.weight", dev: unet.Weights.GetGPUWeight(loraTestLinear), drv: unet.Driver}}
		err := m.removeLocked()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "absent.weight")
		assert.Empty(t, m.applied)
	})
}

func TestLoRAManager_invalidate(t *testing.T) {
	unet, clip, _ := loraTestModel(t)

	t.Run("without models it does nothing", func(t *testing.T) {
		NewLoRAManager(0, 1).invalidate()
	})

	t.Run("with models the compiled caches are released", func(t *testing.T) {
		m := NewLoRAManager(0, 1)
		m.unet, m.clip = unet, clip
		m.invalidate()
		assert.Empty(t, unet.graphCache.entries)
		assert.Nil(t, clip.graphCache.entry)
	})
}

func Test_mergeLoRADelta(t *testing.T) {
	env := newCPUEnv(t)
	drv, eng := env.g.Driver, env.g.Engine

	t.Run("accumulates scale x up x down into a non-zero base", func(t *testing.T) {
		base := seq(15, -1, 0.3)   // 3 x 5
		down := seq(10, 0.2, 0.17) // 2 x 5
		up := seq(6, -0.4, 0.31)   // 3 x 2
		dW := env.up(t, base)
		require.NoError(t, mergeLoRADelta(drv, eng, nil, dW, down, up, 2, 5, 3, -1.25))
		assertCloseF64(t, refLoRAMerge(base, down, up, 2, 5, 3, -1.25), env.down(t, dW, 15), "merged")
	})

	t.Run("rank 1 on a larger matrix", func(t *testing.T) {
		base := seq(64*48, 0, 0.001)
		down := seq(48, 1, 0.01)
		up := seq(64, -1, 0.02)
		dW := env.up(t, base)
		require.NoError(t, mergeLoRADelta(drv, eng, nil, dW, down, up, 1, 48, 64, 0.5))
		assertCloseF64(t, refLoRAMerge(base, down, up, 1, 48, 64, 0.5), env.down(t, dW, 64*48), "rank one")
	})

	t.Run("bad shapes and missing devices are errors", func(t *testing.T) {
		dW := env.up(t, seq(6, 0, 1))
		assert.ErrorContains(t, mergeLoRADelta(nil, eng, nil, dW, nil, nil, 1, 1, 1, 1), "no GPU driver")
		assert.ErrorContains(t, mergeLoRADelta(drv, nil, nil, dW, nil, nil, 1, 1, 1, 1), "no GPU driver")
		assert.ErrorContains(t, mergeLoRADelta(drv, eng, nil, dW, seq(5, 0, 1), seq(4, 0, 1), 2, 3, 2, 1), "bad LoRA shapes")
		assert.ErrorContains(t, mergeLoRADelta(drv, eng, nil, dW, seq(0, 0, 1), seq(0, 0, 1), 0, 3, 2, 1), "bad LoRA shapes")
	})

	t.Run("a weight buffer that is too small is rejected before anything runs", func(t *testing.T) {
		dW := env.up(t, seq(3, 0, 1))
		err := mergeLoRADelta(drv, eng, nil, dW, seq(4, 0, 1), seq(4, 0, 1), 2, 2, 2, 1)
		assert.ErrorContains(t, err, "weight buffer holds 3 values")
	})
}

func Test_inferLoRARank(t *testing.T) {
	t.Run("rank follows from down x up = rank^2 x base", func(t *testing.T) {
		assert.Equal(t, 4, inferLoRARank(4*320, 640*4, 640*320))
		assert.Equal(t, 1, inferLoRARank(2, 2, 4))
	})

	t.Run("inconsistent sizes give zero", func(t *testing.T) {
		assert.Equal(t, 0, inferLoRARank(8, 8, 7))
		assert.Equal(t, 0, inferLoRARank(5, 5, 4))
		assert.Equal(t, 0, inferLoRARank(0, 8, 4))
	})
}
