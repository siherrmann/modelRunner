package device_test

// Every matrix product on the device runs with bf16 operands and fp32 accumulation, about 4e-3 relative
// error per product. Device-versus-host comparisons that pass through products use these tolerances;
// comparisons of everything else (norms, rope, pointwise, optimizer) stay tight.
const (
	productTol   = 1.5e-2 // one projection / one GEMM
	attentionTol = 5e-3   // attention forward and backward (split-bf16 products)
	graphLossTol = 8e-3   // relative loss of a whole small model
	graphGradTol = 0.3    // adapter gradients of a whole small random model: sums of many terms of both signs through several bf16 products; training itself is checked separately
	stepTol      = 5e-2   // parameters after optimizer steps through products, absolute on values of order 1
)
