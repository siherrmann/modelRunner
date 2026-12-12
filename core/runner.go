// The runtime contract every modality pipeline implements.
package core

import (
	"context"
)

// Runner represents the unified interface implemented by all modal pipelines and engines.
type Runner interface {
	Run(ctx context.Context, input any) (any, error)
	Close() error
}
