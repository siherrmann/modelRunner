package embed

import (
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/modalities/encoder"
)

// TODO: add comment
func loadCheckpoint(ctx backend.DriverContext, eng backend.MathEngine, path string, doLowerCaseOverride *bool) (*encoder.LoadedModel, error) {
	model, _, closeFn, err := encoder.LoadFromHFDirectory(ctx, eng, path, doLowerCaseOverride)
	if err != nil {
		return nil, err
	}
	defer func() { _ = closeFn() }()
	return model, nil
}
