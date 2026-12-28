package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// BlockDiffusionOptions configures the decoding of a block-diffusion checkpoint (formats.ModelConfig.BlockDiffusion):
// instead of one token per forward pass, the answer is written in blocks of BlockSize positions that start fully
// masked and are filled in StepsPerBlock denoising passes, the most confident predictions first (BD3LM). Neither value
// is stored in the checkpoint, so both are given here.
type BlockDiffusionOptions struct {
	// BlockSize is the block length the checkpoint was trained with (32 for dLLM's BD3LM models), at most
	// maxDiffusionBlock: a block is one attention tile whose visibility mask has 64 bits.
	BlockSize int
	// StepsPerBlock is the number of denoising passes per block; each pass fixes about BlockSize/StepsPerBlock
	// tokens, so fewer passes is faster and coarser.
	StepsPerBlock int
}

// maxDiffusionBlock bounds BlockSize: the block attention runs as a tree-attention tile, whose per-row visibility
// mask covers 64 slots.
const maxDiffusionBlock = 64

// validate reports options a block-diffusion run cannot use.
func (o BlockDiffusionOptions) validate() error {
	if o.BlockSize < 1 || o.BlockSize > maxDiffusionBlock {
		return fmt.Errorf("block diffusion: block size %d outside [1, %d]", o.BlockSize, maxDiffusionBlock)
	}
	if o.StepsPerBlock < 1 {
		return fmt.Errorf("block diffusion: steps per block %d < 1", o.StepsPerBlock)
	}
	return nil
}

// blockForward runs one forward pass over the tokens at positions [start, start+len(tokens)) of the single
// sequence: every row attends to the cached positions before start and to all rows of the pass, and the pass writes
// the rows' K/V into the cache. With head it also returns, per row, the most probable token and its softmax
// probability.
type blockForward func(start int, tokens []int32, head bool) (ids []int32, conf []float32, err error)

// blockDiffusion is the BD3LM decoding loop of the model card of dLLM's checkpoints, run over a blockForward.
type blockDiffusion struct {
	BlockDiffusionOptions
	maskID int32
	stop   func(int32) bool
}

// generate decodes up to maxNew tokens after prompt and returns them. A stop token ends the run after the block it
// is in: the block is denoised to the end first, as dLLM's own sampler does. A model fixes the stop tokens that pad a
// block's tail early, because they are its surest guesses, and stopping at the first of them left the block's
// answer still masked (a partly converted SmolLM2 answered nothing at all).
//
// Blocks are aligned to multiples of BlockSize from position 0, so the first block after the prompt is only the rest
// of the prompt's last block. The prompt is prefilled block by block, each block seeing itself whole; a generated
// block is denoised in StepsPerBlock passes over its own positions and then committed by one more pass over its
// whole aligned block, so that the cached K/V of every position is the one a fully known block produces (the
// prompt's tail in a shared block sees the generated tokens too).
func (d blockDiffusion) generate(ctx context.Context, prompt []int32, maxNew int, fwd blockForward) ([]int32, error) {
	if err := d.validate(); err != nil {
		return nil, err
	}
	if len(prompt) == 0 {
		return nil, fmt.Errorf("block diffusion: empty prompt")
	}
	bs := d.BlockSize
	for start := 0; start < len(prompt); start += bs {
		if _, _, err := fwd(start, prompt[start:min(start+bs, len(prompt))], false); err != nil {
			return nil, fmt.Errorf("block diffusion: prefill @%d: %w", start, err)
		}
	}
	seq := append([]int32(nil), prompt...)
	for generated := 0; generated < maxNew; {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		start := len(seq)
		n := min(bs-start%bs, maxNew-generated)
		for range n {
			seq = append(seq, d.maskID)
		}
		block := seq[start:]
		stopped := false
		for _, k := range transferSchedule(n, d.StepsPerBlock) {
			if k == 0 {
				continue // a pass that fixes nothing leaves the block as it was
			}
			ids, conf, err := fwd(start, block, true)
			if err != nil {
				return nil, fmt.Errorf("block diffusion: denoise @%d: %w", start, err)
			}
			for _, i := range mostConfident(block, d.maskID, conf, k) {
				block[i] = ids[i]
				stopped = stopped || d.stop(ids[i])
			}
		}
		generated += n
		if stopped {
			break
		}
		if generated < maxNew {
			aligned := start - start%bs
			if _, _, err := fwd(aligned, seq[aligned:], false); err != nil {
				return nil, fmt.Errorf("block diffusion: commit @%d: %w", aligned, err)
			}
		}
	}
	return seq[len(prompt):], nil
}

// transferSchedule is how many of masked tokens each of steps passes fixes: an even split with the remainder going to
// the first passes, so a block shorter than steps fixes one token per pass and then nothing.
func transferSchedule(masked, steps int) []int {
	out := make([]int, steps)
	for i := range out {
		out[i] = masked / steps
		if i < masked%steps {
			out[i]++
		}
	}
	return out
}

// mostConfident returns the indices of the k still-masked positions of block with the highest confidence, highest
// first (fewer when fewer are masked); equal confidences keep position order.
func mostConfident(block []int32, maskID int32, conf []float32, k int) []int {
	var idx []int
	for i, t := range block {
		if t == maskID {
			idx = append(idx, i)
		}
	}
	sort.SliceStable(idx, func(a, b int) bool { return conf[idx[a]] > conf[idx[b]] })
	return idx[:min(k, len(idx))]
}

// resolveBlockDiffusion returns the decoding loop of a block-diffusion checkpoint and nil for an autoregressive one.
// The mask token is the checkpoint's own (its tokenizer_config.json mask_token); options given for an autoregressive
// checkpoint are an error rather than ignored.
func resolveBlockDiffusion(cfg formats.ModelConfig, o BlockDiffusionOptions, tokenizerConfig string, tok *text.BPETokenizer) (*blockDiffusion, error) {
	if !cfg.BlockDiffusion {
		if o != (BlockDiffusionOptions{}) {
			return nil, fmt.Errorf("block diffusion options given for an autoregressive checkpoint (model type is not a2d-*)")
		}
		return nil, nil
	}
	if err := o.validate(); err != nil {
		return nil, fmt.Errorf("block-diffusion checkpoint needs RunnerOptions.BlockDiffusion: %w", err)
	}
	name, err := readMaskToken(tokenizerConfig)
	if err != nil {
		return nil, err
	}
	id := tok.LookupToken(name)
	if id < 0 {
		return nil, fmt.Errorf("block diffusion: mask token %q is not in the vocabulary", name)
	}
	return &blockDiffusion{BlockDiffusionOptions: o, maskID: id, stop: tok.IsStopToken}, nil
}

// readMaskToken reads mask_token of a tokenizer_config.json, given either as the token string or as an added-token
// object with its content.
func readMaskToken(path string) (string, error) {
	data, err := os.ReadFile(path) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return "", fmt.Errorf("block diffusion: mask token: %w", err)
	}
	var cfg struct {
		MaskToken json.RawMessage `json:"mask_token"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return "", fmt.Errorf("block diffusion: %s: %w", path, err)
	}
	var name string
	if json.Unmarshal(cfg.MaskToken, &name) != nil {
		var obj struct {
			Content string `json:"content"`
		}
		if json.Unmarshal(cfg.MaskToken, &obj) == nil {
			name = obj.Content
		}
	}
	if name == "" {
		return "", fmt.Errorf("block diffusion: %s names no mask_token", path)
	}
	return name, nil
}

// blockDiffusionEngine is what decodeBlockDiffusion takes from a GenerateBatched call: whether the model and request
// can run block tiles, the tile runner, and the head's buffers.
type blockDiffusionEngine struct {
	// supported: the model runs through the LLaMA-family graph and the request carries nothing a block tile has no
	// place for (images, a grammar, a memory head, streamed layers).
	supported bool
	// tile runs one forward pass over rows positions of the single sequence with the given tree-attention layout
	// and returns the device range of the rows' final hidden states.
	tile func(rows int, pos, tok []int32, layout treeTileLayout) (backend.DevicePtr, error)

	headVocab, embDim int
	normType          backend.NormType
	normBuf, logits   backend.DevicePtr
	topV, topI        backend.DevicePtr
	progs             *backend.ProgramCache[headProgKey]
	own               func(backend.DevicePtr) backend.DevicePtr
	driverCtx         backend.DriverContext
}

// decodeBlockDiffusion runs the runner's block-diffusion loop over the tiles of e and returns the answer: the
// generated tokens up to the first stop token, with positions a stop left masked dropped.
func (mr *ModelRunner) decodeBlockDiffusion(ctx context.Context, prompt []int32, maxNew int, onToken func(seq int, text string), stats *BatchedStats, e blockDiffusionEngine) ([]string, error) {
	d := mr.diffusion
	if !e.supported {
		return nil, fmt.Errorf("GenerateBatched: block diffusion runs only LLaMA-family graphs, fully resident, without images, grammar or memory head")
	}
	driver := mr.Gpuer.Driver
	if ta, ok := driver.(interface{ TreeAttention() bool }); !ok || !ta.TreeAttention() {
		return nil, fmt.Errorf("GenerateBatched: block diffusion needs the driver's tree attention")
	}
	if mr.lmHeadPtr == nil {
		return nil, fmt.Errorf("GenerateBatched: block diffusion needs the LM head")
	}
	probs, err := driver.Alloc(int64(d.BlockSize) * int64(e.headVocab) * 4)
	if err != nil {
		return nil, fmt.Errorf("GenerateBatched: block diffusion probabilities: %w", err)
	}
	e.own(probs)

	n := d.BlockSize
	layout := make(treeTileLayout, 5*n)
	pos := make([]int32, n)
	ids := make([]int32, n)
	conf := make([]float32, n)
	fwd := func(start int, tokens []int32, head bool) ([]int32, []float32, error) {
		rows := len(tokens)
		// Every row sees every slot of the pass: the tile is one block, bidirectional inside.
		all := ^uint64(0) >> (64 - rows)
		for r := range rows {
			pos[r] = intconv.To[int32](start + r)
			layout[r], layout[rows+r] = pos[r], pos[r]
			layout[2*rows+r], layout[3*rows+r], layout[4*rows+r] = intconv.Wrap[int32](intconv.Wrap[uint32](all)), intconv.Wrap[int32](uint32(all>>32)), intconv.To[int32](start)
		}
		hidden, err := e.tile(rows, pos[:rows], tokens, layout[:5*rows])
		if err != nil {
			return nil, nil, err
		}
		if head {
			p, err := e.progs.GetOr(headProgKey{hidden: hidden.Uintptr() + intconv.Wrap[uintptr](backend.PtrOffsetBytes(hidden)), rows: rows, part: headConfidence}, func() (*backend.Program, error) {
				r := backend.NewRec(mr.Gpuer.Engine, e.driverCtx)
				if mr.finalNormPtr != nil {
					r.Call("RMSNorm", r.Ext(hidden), r.Ext(mr.finalNormPtr), r.Ext(e.normBuf), rows, e.embDim, 1e-6, e.normType)
				}
				mr.recordRotateHeadInput(r, e.normBuf, rows, e.embDim)
				// The matrix-unit GEMM reads the LM head once per 64 rows instead of once per row; its fp16 inputs are
				// the precision of a prefill tile, and the passes rank whole tokens by confidence.
				r.Call("QuantizedMatMulHalf", r.Ext(e.normBuf), r.Ext(mr.lmHeadPtr), r.Ext(e.logits), rows, e.headVocab, e.embDim, mr.lmHeadQuantType)
				r.Call("Softmax", r.Ext(e.logits), r.Ext(probs), rows, e.headVocab, float32(1))
				r.Call("GPUTopKBatch", r.Ext(probs), r.Ext(e.topV), r.Ext(e.topI), 1, e.headVocab, rows)
				return r.Build(nil)
			})
			if err != nil {
				return nil, nil, fmt.Errorf("confidence head: %w", err)
			}
			if err := p.Launch(); err != nil {
				return nil, nil, err
			}
		}
		// The next pass rewrites the position buffer from the host: this one must be done reading it.
		if err := driver.CommitDeferred(e.driverCtx.Stream); err != nil {
			return nil, nil, err
		}
		if err := driver.SynchronizeDevice(); err != nil {
			return nil, nil, err
		}
		if !head {
			return nil, nil, nil
		}
		if err := driver.MemcpyD2H(sliceAsBytes(ids[:rows]), e.topI); err != nil {
			return nil, nil, err
		}
		if err := driver.MemcpyD2H(sliceAsBytes(conf[:rows]), e.topV); err != nil {
			return nil, nil, err
		}
		return ids[:rows], conf[:rows], nil
	}

	t0 := time.Now()
	out, err := d.generate(ctx, prompt, maxNew, fwd)
	if err != nil {
		return nil, fmt.Errorf("GenerateBatched: %w", err)
	}
	var answer []int32
	for _, t := range out {
		if d.stop(t) {
			break
		}
		if t != d.maskID {
			answer = append(answer, t)
		}
	}
	text, err := mr.Tokenizer.Decode(answer)
	if err != nil {
		return nil, fmt.Errorf("GenerateBatched: decode answer: %w", err)
	}
	if stats != nil {
		*stats = BatchedStats{B: 1, PrefillTokens: len(prompt), DecodeTokens: len(answer), DecodeDur: time.Since(t0)}
	}
	if onToken != nil {
		// One call per token, as token-by-token decoding makes them, so a caller counting calls counts tokens.
		for _, t := range answer {
			piece, err := mr.Tokenizer.Decode([]int32{t})
			if err != nil {
				return nil, fmt.Errorf("GenerateBatched: decode token %d: %w", t, err)
			}
			onToken(0, piece)
		}
	}
	return []string{text}, nil
}
