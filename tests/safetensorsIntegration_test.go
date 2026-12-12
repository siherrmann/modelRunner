package tests

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

func createSyntheticSafetensorsFile(t *testing.T, dirPath string, fileName string) string {
	t.Helper()

	convData := make([]byte, 320*4*3*3*4)
	for i := 0; i < 320*4*3*3; i++ {
		binary.LittleEndian.PutUint32(convData[i*4:], math.Float32bits(0.01))
	}

	embdData := make([]byte, 100*320*4)
	for i := 0; i < 100*320; i++ {
		binary.LittleEndian.PutUint32(embdData[i*4:], math.Float32bits(0.01))
	}

	var dataBuffer []byte
	off1Start := uint64(len(dataBuffer))
	dataBuffer = append(dataBuffer, convData...)
	off1End := uint64(len(dataBuffer))

	off2Start := uint64(len(dataBuffer))
	dataBuffer = append(dataBuffer, embdData...)
	off2End := uint64(len(dataBuffer))

	tensorMap := map[string]safetensors.SafetensorMeta{
		"core.diffusion_core.input_blocks.0.0.weight": {
			Dtype:       "F32",
			Shape:       []uint64{320, 4, 3, 3},
			DataOffsets: []uint64{off1Start, off1End},
		},
		"core.embed_tokens.weight": {
			Dtype:       "F32",
			Shape:       []uint64{100, 320},
			DataOffsets: []uint64{off2Start, off2End},
		},
		"token_embd.weight": {
			Dtype:       "F32",
			Shape:       []uint64{100, 320},
			DataOffsets: []uint64{off2Start, off2End},
		},
	}

	headerJSON, err := json.Marshal(tensorMap)
	require.NoError(t, err, "failed to marshal header json")

	headerLen := uint64(len(headerJSON))
	buf := make([]byte, 8+headerLen+uint64(len(dataBuffer)))

	binary.LittleEndian.PutUint64(buf[0:8], headerLen)
	copy(buf[8:8+headerLen], headerJSON)
	copy(buf[8+headerLen:], dataBuffer)

	fullPath := filepath.Join(dirPath, fileName)
	require.NoError(t, os.WriteFile(fullPath, buf, 0644), "failed to write safetensors test file")

	return fullPath
}

func TestSafetensorsDiffusionIntegration(t *testing.T) {
	requireE2E(t)
	if testing.Short() {
		t.Skip("Skipping safetensors integration test in short mode")
	}
	tmpDir := t.TempDir()
	stPath := createSyntheticSafetensorsFile(t, tmpDir, "test_core.safetensors")

	t2iRunner, err := diffusion.NewTextToImageRunnerWithModel(stPath, gpuer.PLATFORM_AUTO, core.OFFLOAD_RAM, false)
	require.NoError(t, err, "Failed to initialize TextToImageRunner with safetensors")
	defer t2iRunner.Close()

	require.NotNil(t, t2iRunner.Provider, "expected Provider to be initialized from safetensors file")

	assert.True(t, t2iRunner.Provider.HasTensor("core.diffusion_core.input_blocks.0.0.weight"), "expected Provider to contain UNet conv_in weight tensor")
}

func TestSafetensorsLLMIntegration(t *testing.T) {
	requireE2E(t)
	if testing.Short() {
		t.Skip("Skipping safetensors integration test in short mode")
	}
	tmpDir := t.TempDir()
	stPath := createSyntheticSafetensorsFile(t, tmpDir, "test_llm.safetensors")

	mr, err := llm.NewModelRunner(stPath, llm.RunnerOptions{Platform: gpuer.PLATFORM_AUTO, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0})
	require.NoError(t, err, "Failed to initialize ModelRunner with safetensors")
	defer mr.Close()

	require.NotNil(t, mr.Extractor, "expected Extractor to be initialized")
}
