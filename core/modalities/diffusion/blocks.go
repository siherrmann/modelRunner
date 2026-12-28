package diffusion

import "math/rand"

// The host-driven block forwards (one Eager dispatch per op: ResNet, attention, feed-forward, spatial transformer, up / down
// sampling) and their dispatch helpers are gone: the U-Net, the VAE decoder and the text encoders run as compiled graphs
// (see unetGraphRunner.go, unetGraphVAE.go, unetGraphCLIP.go); the originals are archived in
// _quarantine/t6d-b2-2026-10-31/modelrunner/modalities/diffusion/.

// GenerateGaussianNoise returns numElements standard-normal samples from the seeded generator (the initial latent noise).
func GenerateGaussianNoise(numElements int, seed int64) []float32 {
	if seed == 0 {
		seed = 42
	}
	r := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	out := make([]float32, numElements)
	for i := 0; i < numElements; i++ {
		out[i] = float32(r.NormFloat64())
	}
	return out
}
