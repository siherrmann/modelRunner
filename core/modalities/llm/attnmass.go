package llm

import (
	"bytes"
	"context"
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// attnmass.go (Attn experiment, baseline/Attn-report.md): the measurement entry point of the promptless attention selection. One prefill of the production compiled
// path whose program carries program.OP_ATTN_BLOCK_MASS after the attention of every layer (graph/blocks/attnmass.go): the question rows' attention mass per key segment is
// accumulated on the device, layer / head mean and block-length normalisation included (backend/attnmass.go). The host uploads the segment table and reads back the reduced
// vector (a few hundred floats; the detail tensor only when asked for, for analysis).
//
// One sequence per call (B = 1). A model that streams layers (RunnerOptions.GPULimitMB, the arena of the coder: part of the layers in host memory, staged into VRAM layer by layer) is measured by the same op: the per-layer programs of the streaming prefill carry the tap with the same slots, the same accumulator buffer and the same early stop as the one program of a resident model (batched.go, graphs.BuildLayered). The K cache is read in the pool format (fp32, q8_0, q4_1: dequantized in the kernel),
// layers with a learned attention sink pass the sink logits to the op, hybrid models (qwen35: DeltaNet + softmax layers) tap their full-attention layers only; linear-attention layers have
// no softmax attention and no slot (AttnMassRequest.Layers lists the tapped layers in build order).
// The prefill covers positions [0, len(tokens)-1) -- the last token is the decode input -- so QEnd of the config must not exceed len(tokens)-1.

// AttnMassRequest is one measurement. Cfg describes the segments and the query rows; the engine fills Cfg.NSlots / MaxHeads / SlotWeight after the program is built.
type AttnMassRequest struct {
	Cfg backend.AttnMassConfig
	// LayerWeights chooses the layers of the reduced vector from the build-order description of the attention layers (the global / local / shared-KV
	// structure of the model). nil: weight 1 for every supported layer. The returned slice has one entry per layer.
	LayerWeights func(layers []blocks.AttnMassLayer) []float32
	// Detail also reads back the detail tensor [group][slot][head][bucket] (analysis only; costs a larger download) and keeps every layer of the model in the prefill
	// (see StoppedAfter).
	Detail bool
	// HeadWeights, when set, gives the weights of the heads of one layer in the reduced vector (nil result: the layer's LayerWeights / nHeads for every head).
	HeadWeights func(l blocks.AttnMassLayer) []float32

	// Filled by the call.
	Layers []blocks.AttnMassLayer
	// StoppedAfter is the number of layers the prefill ran when it stopped early (0: all of them). Without Detail the prefill always stops after the last layer that carries a weight
	// in the reduced vector (nothing behind it can change the vector; for Gemma-4-E4B with the chosen heads in layers 17 / 23 / 29 that is 30 of 42 layers). The KV of the layers left
	// out is then not written, so the call empties its prefix-cache region before returning (the other regions are untouched). Hybrid models stop behind the layer of the last weighted slot (blocks.AttnMassLayer.Layer); a runner with a chunk store always runs in full.
	StoppedAfter int
	Result       backend.AttnMassResult
}

// attnMassRun is the engine side state of one request inside a GenerateBatched call.
type attnMassRun struct {
	req   *AttnMassRequest
	cfg   backend.AttnMassConfig
	buf   backend.DevicePtr
	bytes int
	hdr   []byte // the uploaded header words (segments, query range, flags): what a failed read-back is compared against
}

// attnMassBuildOn turns the tap on for the program built next.
func attnMassBuildOn() {
	blocks.AttnMassBuild = true
	blocks.AttnMassLayers = nil
	blocks.AttnMassCurrentLayer = -1
}

// attnMassBuildOff turns it off and returns the run state (config completed with the layers the program carries).
// takeAttnMassLayers turns the tap off and hands over the layers the program just built carries.
func takeAttnMassLayers() []blocks.AttnMassLayer {
	blocks.AttnMassBuild = false
	layers := blocks.AttnMassLayers
	blocks.AttnMassLayers = nil
	return layers
}

func attnMassBuildOff(req *AttnMassRequest) (*attnMassRun, error) {
	layers := takeAttnMassLayers()
	if len(layers) == 0 {
		return nil, fmt.Errorf("AttnMass: the program has no attention layer carrying the tap")
	}
	cfg := req.Cfg
	cfg.NSlots = len(layers)
	cfg.Detail = req.Detail // the kernel writes the detail tensor only when asked (and then skips zero-weight (layer, head) pairs otherwise)
	cfg.MaxHeads = 0
	for _, l := range layers {
		cfg.MaxHeads = max(cfg.MaxHeads, l.NHeads)
	}
	w := make([]float32, len(layers))
	if req.LayerWeights != nil {
		w = req.LayerWeights(layers)
		if len(w) != len(layers) {
			return nil, fmt.Errorf("AttnMass: LayerWeights returned %d weights for %d layers", len(w), len(layers))
		}
	} else {
		for i := range w {
			w[i] = 1
		}
	}
	// the reduced vector averages the heads of a layer (weight w/nHeads each); req.HeadWeights, when set, replaces a layer's row
	cfg.Weight = make([][]float32, len(layers))
	for i, l := range layers {
		if !l.Supported {
			w[i] = 0
		}
		cfg.Weight[i] = make([]float32, l.NHeads)
		for h := range cfg.Weight[i] {
			cfg.Weight[i][h] = w[i] / float32(l.NHeads)
		}
		if req.HeadWeights != nil && l.Supported {
			if hw := req.HeadWeights(l); hw != nil {
				cfg.Weight[i] = hw
			}
		}
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	req.Layers = layers
	return &attnMassRun{req: req, cfg: cfg, bytes: cfg.Bytes()}, nil
}

// cutTo returns the run for the program that was rebuilt with fewer layers: the weights chosen on the full list stay as they were (the callbacks of the request are not asked again,
// so they never see a shorter list than the model has).
func (a *attnMassRun) cutTo() (*attnMassRun, error) {
	layers := takeAttnMassLayers()
	if len(layers) == 0 || len(layers) > len(a.cfg.Weight) {
		return nil, fmt.Errorf("AttnMass: the shortened program carries %d layers, the weights cover %d", len(layers), len(a.cfg.Weight))
	}
	cfg := a.cfg
	cfg.NSlots = len(layers)
	cfg.Weight = a.cfg.Weight[:len(layers)]
	cfg.MaxHeads = 0
	for _, l := range layers {
		cfg.MaxHeads = max(cfg.MaxHeads, l.NHeads)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	a.req.Layers = layers
	return &attnMassRun{req: a.req, cfg: cfg, bytes: cfg.Bytes()}, nil
}

// lastWeighted is the number of layers up to and including the last slot that carries a non-zero weight (0: none).
func (a *attnMassRun) lastWeighted() int {
	last := 0
	for s, row := range a.cfg.Weight {
		for _, w := range row {
			if w != 0 {
				last = s + 1
				break
			}
		}
	}
	return last
}

// attnMassStopLayers is the number of layers the prefill needs for the slots up to `last` (the last one carrying a weight), 0 when it must run in full. With one tap per layer the
// slot is the layer; a hybrid model (linear-attention layers carry no tap) names the layer of every slot (blocks.AttnMassLayer.Layer). Any other model whose slots are not its
// layers, or a builder that does not say, runs in full.
func attnMassStopLayers(layers []blocks.AttnMassLayer, last, numLayers int, hybrid bool) int {
	if last <= 0 || last > len(layers) {
		return 0
	}
	n := 0
	switch {
	case len(layers) == numLayers:
		n = last
	case hybrid && layers[last-1].Layer >= 0:
		n = layers[last-1].Layer + 1
	}
	if n <= 0 || n >= numLayers {
		return 0
	}
	return n
}

// begin allocates and zeroes the accumulator buffer with the encoded tables.
func (a *attnMassRun) begin(driver backend.GPUDriver) error {
	img, err := a.cfg.Encode()
	if err != nil {
		return err
	}
	a.hdr = img[:min(len(img), backend.AttnMassHdr*4)]
	if a.buf, err = driver.Alloc(int64(len(img))); err != nil || a.buf == nil {
		return fmt.Errorf("AttnMass: alloc %d B accumulator buffer: %v", len(img), err)
	}
	return driver.MemcpyH2D(a.buf, img)
}

// finish reads the result back (after the prefill sync).
func (a *attnMassRun) finish(driver backend.GPUDriver) error {
	n := backend.AttnMassDetail * 4
	if a.req.Detail {
		n = a.bytes
	}
	b := make([]byte, n)
	if err := driver.MemcpyD2H(b, a.buf); err != nil {
		return fmt.Errorf("AttnMass: read back: %w", err)
	}
	a.req.Result = a.cfg.Decode(b, a.req.Detail)
	var sum float64
	for _, v := range a.req.Result.Reduced[0] {
		sum += float64(v)
	}
	if sum <= 0 || sum != sum {
		return fmt.Errorf("AttnMass: no question row was measured (query rows [%d, %d), mass %v, accumulator header %s)", a.cfg.QStart, a.cfg.QEnd, sum, a.headerState(driver))
	}
	return nil
}

// MeasureAttnMass runs the measurement on tokens (BOS included by the caller). Every row is prefilled (the call plans no reuse) in the region of the prefix cache nobody wants, and that region is emptied afterwards: the KV of the other conversations stays valid.
func (mr *ModelRunner) MeasureAttnMass(ctx context.Context, tokens []int32, req *AttnMassRequest) (BatchedStats, error) {
	var bs BatchedStats
	if req == nil {
		return bs, fmt.Errorf("MeasureAttnMass: nil request")
	}
	if req.Cfg.QEnd > len(tokens)-1 {
		return bs, fmt.Errorf("MeasureAttnMass: query rows end at %d but the prefill covers positions below %d", req.Cfg.QEnd, len(tokens)-1)
	}
	if mr.lmHeadPtr == nil { // a tied head is resolved by the first generate call
		if _, err := mr.GenerateBatched(ctx, [][]int32{{tokens[0]}}, text.SamplingConfig{Temperature: 0}, 1, nil, nil, &BatchedExtras{ImageTokenID: -1}); err != nil {
			return bs, err
		}
	}
	req.StoppedAfter = 0
	_, err := mr.GenerateBatched(ctx, [][]int32{tokens}, text.SamplingConfig{Temperature: 0}, 1, nil, &bs, &BatchedExtras{ImageTokenID: -1, AttnMass: req})
	return bs, err
}

// headerState says whether the header words of the accumulator buffer still hold what begin uploaded: a clobbered header means the kernels returned early on a malformed table,
// an intact one means the rows were never visited or their scores were not finite. Only used to explain a failed read-back.
func (a *attnMassRun) headerState(driver backend.GPUDriver) string {
	b := make([]byte, len(a.hdr))
	if err := driver.MemcpyD2H(b, a.buf); err != nil {
		return fmt.Sprintf("unreadable (%v)", err)
	}
	if bytes.Equal(b, a.hdr) {
		return "intact"
	}
	return "clobbered"
}
