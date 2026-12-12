package graphs

// LayerLimit, when > 0, makes the batched builders (Gemma 4 E / A, LLaMA family, Flint) emit only the first LayerLimit layers. Everything that depends on the model's layer count
// -- the per-layer embedding update, which layers share another layer's K/V -- still sees the real count, so the layers that are built are exactly those of the full program.
// The attention measurement (llm.AttnMassRequest) uses it to stop the prefill after the last layer whose attention it reads. It is set around one build and reset to 0 by the caller.
var LayerLimit int

// layersToBuild is the number of layers a batched builder emits for a model of numLayers layers.
func layersToBuild(numLayers int) int {
	if LayerLimit > 0 && LayerLimit < numLayers {
		return LayerLimit
	}
	return numLayers
}
