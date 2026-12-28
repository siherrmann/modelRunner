package modelmanager

import (
	"context"
	"testing"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
	"github.com/siherrmann/modelrunner/model"
	"github.com/stretchr/testify/require"
)

// tinyLayers is the layer count of the toy model: enough that its minimal floor leaves cold layers.
const tinyLayers = 32

// tinyLoaded loads the toy checkpoint at path at its floor on the CPU platform.
func tinyLoaded(ctx context.Context, md model.Model, path string, arena *llm.SharedWeightArena, parked *llm.ParkedKV) (*LoadedModel, error) {
	mr, err := llm.NewModelRunner(path, llm.RunnerOptions{Platform: gpuer.PLATFORM_CPU, KVQuant: "fp32", KVBudgetBytes: 64 << 20, KVCacheSeqs: 1,
		ContextLength: 512, MinimalFloor: true, Arena: arena, ParkedKV: parked})
	if err != nil {
		return nil, err
	}
	return NewLoadedModel(ctx, md, mr, 1), nil
}

// tinyModel is a loaded toy model that is closed with the test.
func tinyModel(t *testing.T, arena *llm.SharedWeightArena) *LoadedModel {
	t.Helper()
	lm, err := tinyLoaded(context.Background(), model.Model{ID: "tiny"}, llmtest.WriteTinyQwen35GGUF(t, tinyLayers, 3), arena, nil)
	require.NoError(t, err)
	t.Cleanup(lm.Close)
	return lm
}

// generate runs a short greedy generation and returns its statistics.
func generate(t *testing.T, lm *LoadedModel, prompt ...int32) llm.BatchedStats {
	t.Helper()
	var st llm.BatchedStats
	_, err := lm.Pipe.GenerateBatched(context.Background(), [][]int32{prompt}, text.SamplingConfig{TopP: 1}, 2, nil, &st, &llm.BatchedExtras{ImageTokenID: -1})
	require.NoError(t, err)
	return st
}

// memDriver is a driver that reports the given device memory and optionally fails to synchronise.
type memDriver struct {
	backend.GPUDriver
	free, total int64
	syncErr     error
}

func (d memDriver) FreeMemory() (free, total int64) { return d.free, d.total }

func (d memDriver) SynchronizeDevice() error {
	if d.syncErr != nil {
		return d.syncErr
	}
	return d.GPUDriver.SynchronizeDevice()
}

// useDriver puts d in front of the driver of lm until the test ends.
func useDriver(t *testing.T, lm *LoadedModel, d memDriver) {
	t.Helper()
	old := lm.Pipe.Gpuer.Driver
	d.GPUDriver = old
	lm.Pipe.Gpuer.Driver = d
	t.Cleanup(func() { lm.Pipe.Gpuer.Driver = old })
}
