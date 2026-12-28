package formats

// NemoChonk describes the parts of Mistral's NemoChonk architecture (GGUF "nemochonk") that no other model has: experts that work in a narrower
// latent space, a gated delta recurrence with several updates per token, and an index of its own for the sparse attention.
type NemoChonk struct {
	LatentDim   int     // width in which the routed experts read and write
	Updates     int     // delta-rule updates of the recurrence per token
	DecayMin    float32 // lower bound of its log decay, 0 = none
	IndexEPS    float32 // of the layer norms in front of the attention index
	LogitBias   bool    // the bias of the router belongs to its logits instead of its scores
	Activation  float32 // soft bound of the squared-ReLU units
	LayerHasFFN []bool  // the other layers end after their mixer
}
