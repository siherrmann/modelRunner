package knowledge

import (
	"fmt"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// DefaultKVBudgetBytes is the KV budget of a runner opened by OpenRunner when the caller gives none.
const DefaultKVBudgetBytes int64 = 4 << 30

// OpenRunner loads a decoding model (GGUF path) on the platform ("auto", "cpu", "rocm", "cuda", "metal") with the runner's defaults (weights resident, KV format q8_0,
// compiled batched path). It is the one place the functions of this package tree open a model; an application that runs several of them on the SAME model (selection +
// answer + head) opens it once here and hands the runner to each through its Options.Runner, so the weights exist once on the device.
func OpenRunner(model, platform string, kvBudgetBytes int64) (*llm.ModelRunner, error) {
	pl, err := gpuer.ParsePlatform(platform)
	if err != nil {
		return nil, err
	}
	if kvBudgetBytes <= 0 {
		kvBudgetBytes = DefaultKVBudgetBytes
	}
	mr, err := llm.NewModelRunner(model, llm.RunnerOptions{Platform: pl, OffloadStorage: core.OFFLOAD_RAM, PinnedRatio: 1.0, KVBudgetBytes: kvBudgetBytes})
	if err != nil {
		return nil, fmt.Errorf("knowledge: open %s: %w", model, err)
	}
	return mr, nil
}
