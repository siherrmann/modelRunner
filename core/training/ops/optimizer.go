package ops

// Optimizer updates parameters from their accumulated gradients. The host
// implementation is optim.AdamW; a device that can keep parameters, gradients and
// moments resident (package gpu) provides its own through OptimizerFactory, so a
// large adapter never round-trips through the host.
type Optimizer interface {
	// ScaleClip multiplies every gradient by scale, then clips the global gradient
	// norm to max (max <= 0 disables clipping). It returns the norm before clipping.
	ScaleClip(params []*Param, scale float32, max float64) float64
	// Step applies one update at learning rate lr to every trainable parameter that
	// has a gradient. It does not clear gradients.
	Step(params []*Param, lr float64)
	// Snapshot and Restore copy the optimizer state for rollback.
	Snapshot() any
	Restore(state any)
}

// OptimizerFactory is implemented by a Dev that provides a device optimizer.
type OptimizerFactory interface {
	NewOptimizer(weightDecay float64) Optimizer
}
