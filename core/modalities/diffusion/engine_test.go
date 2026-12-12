package diffusion

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
)

func newTestEngine(t *testing.T) *DiffusionEngine {
	t.Helper()
	eng, err := NewDiffusionEngine(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false, nil)
	require.NoError(t, err)
	require.NotNil(t, eng)
	t.Cleanup(func() { _ = eng.Base.Close() })
	return eng
}

func TestNewDiffusionEngine(t *testing.T) {
	t.Run("builds all components on top of one base runner", func(t *testing.T) {
		eng := newTestEngine(t)
		assert.NotNil(t, eng.Base)
		assert.NotNil(t, eng.VAE)
		assert.NotNil(t, eng.CLIP1)
		assert.NotNil(t, eng.UNet)
		assert.Nil(t, eng.CLIP2)
		assert.Nil(t, eng.LoRA)
		assert.Nil(t, eng.ControlNet)
		assert.Nil(t, eng.GGUFReader)
		sched, ok := eng.Scheduler.(*NoiseScheduler)
		require.True(t, ok)
		assert.Equal(t, SchedulerType(SCHEDULER_EULER), sched.Type, "default scheduler is Euler")
	})

	t.Run("the reader is handed to the components", func(t *testing.T) {
		reader := parseTinyGGUF(t, map[string][]float32{"a": {1}})
		eng, err := NewDiffusionEngine(gpuer.PLATFORM_CPU, core.OFFLOAD_RAM, false, reader)
		require.NoError(t, err)
		defer eng.Base.Close()
		assert.Same(t, reader, eng.GGUFReader)
		assert.Same(t, reader, eng.UNet.GGUFReader)
	})
}

func TestDiffusionEngine_SetScheduler(t *testing.T) {
	eng := newTestEngine(t)

	tests := []struct {
		name string
		in   string
		want SchedulerType
	}{
		{"euler", "euler", SCHEDULER_EULER},
		{"dpm_solver", "dpm_solver", SCHEDULER_DPM_SOLVER},
		{"ddim", "ddim", SCHEDULER_DDIM},
		{"unknown names fall back to DDIM", "bogus", SCHEDULER_DDIM},
		{"empty falls back to DDIM", "", SCHEDULER_DDIM},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			eng.SetScheduler(tc.in)
			sched, ok := eng.Scheduler.(*NoiseScheduler)
			require.True(t, ok)
			assert.Equal(t, tc.want, sched.Type)
			assert.Equal(t, 1000, sched.NumTrainTimesteps)
		})
	}
}

func TestDiffusionEngine_AttachLoRA(t *testing.T) {
	eng := newTestEngine(t)
	lora := NewLoRAManager(4.0, 1.0)
	eng.AttachLoRA(lora)
	assert.Same(t, lora, eng.LoRA)
	eng.AttachLoRA(nil)
	assert.Nil(t, eng.LoRA)
}

func TestDiffusionEngine_AttachControlNet(t *testing.T) {
	eng := newTestEngine(t)
	cnet := NewControlNetRunner(eng.Base, nil)
	eng.AttachControlNet(cnet)
	assert.Same(t, cnet, eng.ControlNet)
	eng.AttachControlNet(nil)
	assert.Nil(t, eng.ControlNet)
}

func TestDiffusionEngine_GenerateImage(t *testing.T) {
	eng := newTestEngine(t)

	t.Run("a tiny generation returns an image of the requested size", func(t *testing.T) {
		img, err := eng.GenerateImage(context.Background(), "a minimal test", 64, 64, 1, 7.5)
		skipIfNoCompiledPath(t, err)
		require.NoError(t, err)
		require.NotNil(t, img)
		assert.Equal(t, 64, img.Width)
		assert.Equal(t, 64, img.Height)
		assert.Equal(t, 3, img.Channels)
		assert.Len(t, img.Data, 3*64*64)
	})
}
