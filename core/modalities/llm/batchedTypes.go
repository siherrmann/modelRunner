package llm

import (
	"encoding/binary"
	"hash/fnv"
	"sync"
	"time"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/media/text"
)

const (
	// mmaTileRows is mg_gemm_mma's M-dimension threadgroup tile (MG_MMA_NR1 in
	// quantization.metal), and prefill's tile size must be a multiple of it.
	//
	// Every prefill dispatch is exactly T rows tall (the ragged final tile is
	// padded with clamped repeats of the last real position, not shortened),
	// so the GEMM always launches ceil(T/64) tile rows. When T is not a
	// multiple of 64 the last tile row is partially masked, and measurement on
	// Qwen3.8-27B-Q4_0 puts that at roughly 40% MORE time per PADDED row than
	// an exact multiple doing the identical amount of padded work: at a
	// 490-token prompt T=245 and T=256 both dispatch 512 padded rows, yet
	// T=245 takes 21.2s against T=256's 14.9s. T=164 vs T=192 (576 padded rows
	// each) reproduces it: 21.5s vs 15.9s.
	MMA_TILE_ROWS = 64 // TODO: add info
)

// The per-request inputs and per-run statistics of the batched decode path.
// Split out of batched.go in round 3 so that file holds the decode driver
// itself, matching the one-file-per-concern layout of
// github.com/siherrmann/queuer.

// BatchedExtras carries the optional per-request features of the (now sole)
// batched decode path — visual prefixes and speculative-decode tuning.
// nil == plain text generation. All fields are optional.
type BatchedExtras struct {
	// VisualEmbeds: a device buffer of numVisualTokens contiguous [embDim]float32
	// image-patch embeddings (already projected into the LLM hidden space). When
	// non-nil, prompt positions equal to ImageTokenID are filled from here
	// instead of the token-embedding table, in order (the k-th ImageTokenID
	// position in a sequence -> VisualEmbeds row k, wrapped mod numVisualTokens).
	// Shared by every row; RowVisual gives each row its own.
	VisualEmbeds    backend.DevicePtr
	NumVisualTokens int
	ImageTokenID    int32 // -1 (or <0) => no image splicing
	// MediaTokenIDs are further placeholder token ids (audio, ...) spliced from
	// the very same VisualEmbeds stream as ImageTokenID: every prompt position
	// holding ImageTokenID or any MediaTokenIDs entry takes the next row, in
	// prompt order, so a caller mixing modalities concatenates the projected
	// embeddings of its media in the order the placeholders appear. With
	// ImageTokenID < 0 this is the only splice trigger (an audio-only prompt).
	MediaTokenIDs []int32

	// PLETokenIdentityPadID: the token id to substitute for ImageTokenID
	// positions ONLY when building the "token identity" half of a per-layer
	// embedding (PLE) table lookup (Gemma-4/3N-style architectures --
	// modalities/llm/graphs/gemma4E.go's PLEUpdateWithScale). nil (the
	// zero value, so every existing BatchedExtras literal that predates
	// this field stays byte-for-byte unaffected) => no substitution. A
	// plain int32 sentinel (e.g. -1) was deliberately NOT used here: the
	// real pad id is 0 for gemma-4-E4B-it, indistinguishable from an
	// unset int32's own zero value, which would have silently turned this
	// on for every non-PLE VLM caller (olmOCR-2, Qwen2.5-VL, ...) the
	// moment this field was added.
	//
	// Confirmed directly against the real HF transformers reference
	// (Gemma4Model.forward / Gemma4TextModel.get_per_layer_inputs):
	// per_layer_inputs' token-identity embedding lookup is computed from
	// llm_input_ids, NOT the raw prompt input_ids -- llm_input_ids is
	// input_ids with every image-sentinel position (input_ids ==
	// image_token_id) replaced by config.text_config.pad_token_id (0 for
	// gemma-4-E4B-it's real checkpoint) BEFORE that lookup runs. This has
	// nothing to do with the actual visual content: the "context-aware"
	// half of the PLE table (the spliced VisualEmbeds projection) already
	// correctly uses the real per-image embedding regardless of this field,
	// and the ordinary token-embedding lookup that seeds the residual
	// stream is unaffected too (Go, like HF, immediately overwrites that
	// row with the spliced visual embedding -- see vlmActive's splice loop
	// in batched.go). Only the PLE token-identity component was reading the
	// image sentinel's own (meaningless, never-trained-for-this-purpose)
	// per_layer_token_embd row instead of pad's, corrupting the "combined"
	// per-layer input at every image-boundary position and compounding
	// through the per-layer highway at every transformer layer -- found by
	// decomposing HF's real per_layer_inputs computation into its
	// token-identity/context-aware/combined parts (scratchpad
	// decompose_ple.py) and matching Go's own per-layer table
	// bit-for-bit against the "RAWIDS" (buggy)
	// variant, not the "REAL" (HF-correct) one. A real, previously-masked
	// bug: an exact-reference-embedding override-splice test
	// still produced a "please provide the
	// image" denial for test_mountain.jpg even with a byte-for-byte HF
	// vision embedding and a byte-for-byte HF prompt token sequence spliced
	// in, isolating the remaining defect to this decoder-side PLE
	// computation rather than any vision-tower or prompt-template issue.
	PLETokenIdentityPadID *int32

	// MRoPETPos, MRoPEHPos, MRoPEWPos: Qwen2-VL/Qwen2.5-VL's multimodal RoPE
	// (M-RoPE) per-PROMPT-POSITION (temporal, height, width) triples — see
	// modelrunner/modalities/vlm.ComputeMRoPEPositions, whose .T/.H/.W output
	// this is, unchanged. They describe the one row of a batch of one (a batch of
	// several rows gives each its own through RowVisual) and must each have length
	// == len(prompts[0]) or be nil. nil (the default) => ordinary
	// single-axis RoPE, exactly like every non-VLM request.
	//
	// These are positions for the ROTARY embedding ONLY -- KV-cache slot
	// addressing (SeqPos, internal to GenerateBatched) stays the ordinary
	// sequential row index regardless; an image token's K/V still land in
	// the KV slot its position in the prompt gives it. See
	// gpuer's OpMRoPERotate doc comment for the split this mirrors.
	MRoPETPos, MRoPEHPos, MRoPEWPos []int32
	// MRoPESections is the model's rope.dimension_sections' first two entries
	// (e.g. [16,24] for olmOCR-2/Qwen2.5-VL-7B's [16,24,24] -- the third is
	// implied, headDim/2 minus the first two). Meaningless unless the
	// position arrays above are set.
	MRoPESections [2]int
	// MRoPEPositionDelta offsets every DECODED token's position relative to
	// its plain index in the sequence -- see
	// vlm.MRoPEPositions.PositionDelta's own doc comment for why an
	// image-bearing prompt needs this (an image spends more tokens than it
	// advances position by, so decode's position counter starts behind the
	// token count once one has been seen). 0 for a plain-text request, where
	// it is exactly what already happens today.
	MRoPEPositionDelta int32

	// Speculative decode strategy list (off|auto|brain|jacobi, resolved by resolveSpeculative).
	// nil/empty => the runner's own setting. Every row speculates for itself; DraftTokens / JacobiWindow size the guesses.
	Speculative  []string
	DraftTokens  int
	JacobiWindow int

	// Grammar restricts what the batch may emit to a token-level automaton,
	// for tool calling and anything else with a fixed syntax. nil leaves
	// decoding unconstrained, which is what every existing caller gets.
	//
	// It is faster than not constraining, not slower: where the grammar has
	// one legal continuation no forward pass is needed, and where it has a
	// few the decoder gathers their logits instead of reducing the whole
	// vocabulary to rank them. See Constrainer.
	Grammar *Constrainer

	// RowConfigs and RowMaxTokens give each row its own sampling configuration and
	// its own generation budget, so requests that differ in either still share one
	// batch. Either is optional: nil (or a length other than the batch size) means
	// every row takes the call's config / maxNewTokens; a RowMaxTokens entry <= 0
	// means the call's maxNewTokens for that row. The call's maxNewTokens stays the
	// ceiling on the whole decode loop, so a caller passes the largest budget there.
	RowConfigs   []text.SamplingConfig
	RowMaxTokens []int

	// CheckpointAt: per row, prompt positions where a hybrid (recurrent) model should keep a state checkpoint while prefilling, so that the
	// next call whose prompt shares the prefix up to there resumes from it (the endless-memory text reader marks the end of the hot history).
	CheckpointAt [][]int
	// ExactCheckpoints takes the checkpoints at exactly the wanted positions (a partial tile of padding is computed) instead of the last tile boundary before them.
	ExactCheckpoints bool

	// RowVisual gives each row its own image content (see RowVisual); nil means
	// the single-row fields above apply. When set it needs one entry per prompt,
	// a zero entry being a text-only row.
	RowVisual []RowVisual

	// MemHead (W13, memhead.go): a memory head (backend.MemoryHead) that corrects the logits of every decode / verification row from stored places, on the device, between the
	// LM head and the sampler. nil (the default, every existing caller): off, the call is byte-identical to one without the field.
	MemHead backend.MemoryHead

	// PrefillSink (W13) receives the head input of every prefill tile of the call (the write side of the memory head). nil: off, no extra work.
	PrefillSink backend.PrefillSink
	// AttnMass (Attn experiment, attnmass.go) measures the question rows' attention mass per key segment during the prefill, on the device. nil: off, the call is
	// byte-identical to one without the field. One sequence, fp32 KV, no streamed / hybrid layers.
	AttnMass *AttnMassRequest
	// TapLayers > 0 builds the prefill program with only that many layers, so the prefill tap (PrefillSink) delivers the NORMED hidden state after layer TapLayers
	// instead of the last one: the contextual rows of a middle layer (knowledge/tokenrows reads its rows this way). 0 = all layers = unchanged. Only meaningful
	// together with PrefillSink and 1 new token; the KV of the skipped layers is not written.
	TapLayers int

	// ChunkSpans (persistent chunk store, free chunks): per row, token spans [start,end) of
	// that row prompt that are reusable on their own -- a document, a file, a tool spec --
	// and may have been stored standalone with ModelRunner.PutFreeChunk. A stored span is
	// loaded at its place in the prompt (K rotated to its new position on the GPU) instead
	// of prefilled, and its first ChunkRepairRatio share of tokens is recomputed through
	// every layer so it attends to the context in front of it (seam repair). The result is
	// close to, not identical with, a full prefill; leave nil for exact behaviour.
	ChunkSpans [][][2]int
	// ChunkRepairRatio is the share of a free chunk tokens recomputed (0 = 0.15; clamped to
	// 0.05..0.3).
	ChunkRepairRatio float64

	// Slots > 0 (and < len(prompts)) turns on CONTINUOUS BATCHING (S2, baseline/S2-design.md): the
	// call runs at most Slots rows at once and len(prompts) is the request queue. The moment a
	// row finishes (stop token or its own budget) its slot is refilled with the next queued
	// request: that request is prefilled between two decode rounds while the other rows keep
	// their place, so the decode dispatch stays Slots wide instead of shrinking while the last
	// long rows finish. Everything the caller indexes by request (results, onToken, RowConfigs,
	// RowMaxTokens, Truncated, OnRowDone) uses the request's index in prompts, not the slot.
	// The longest prefix shared by ALL prompts (instruction / schema) is prefilled once and its
	// KV region copied into every slot on entry (not for hybrid models). 0: all prompts at once,
	// as before. Not combinable with Grammar, images / M-RoPE, streaming, PrefillSink.
	Slots int
	// RowKeys gives each request its RNG stream key for the device sampler (default: its index in
	// prompts). A request's sampled tokens depend on (seed, key, position) only, so giving a
	// request the key it would have in a call of its own reproduces that call's tokens.
	RowKeys []int
	// AdmitMin: free slots to wait for before queued requests enter (0 = Slots/4, min 1); entering rows share one prefill dispatch.
	AdmitMin int
	// OnRowDone is called (on the generating goroutine) as soon as a request has finished, with
	// its full text and whether it was cut off by its budget.
	OnRowDone func(req int, text string, truncated bool)
}

// BatchedStats reports the prefill / decode split for a GenerateBatched run.
// PrefillTokens = sum of prompt lengths across the batch; DecodeTokens = sum of
// generated (non-EOS) tokens across the batch. Durations are wall-clock for the
// respective GPU phases.
type BatchedStats struct {
	B                           int
	PrefillTokens, DecodeTokens int
	// CachedTokens is how many prompt tokens were taken from the prefix cache
	// instead of being prefilled (PrefillTokens counts only the ones that were).
	CachedTokens          int
	PrefillDur, DecodeDur time.Duration

	// Decode-phase sub-timings (wall clock, summed over all steps) — for
	// profiling where a batched decode step spends its time:
	//   DecodeLayersDur = the batched 42-layer ExecutePlanned
	//   DecodeHeadDur   = LM-head tail (RMSNorm + logits GEMV + top-k)
	//   DecodeSyncDur   = DecodeGPUWaitDur + DecodeHostDur (kept for callers)
	//
	// DecodeSyncDur used to be one opaque bucket covering the commit, the
	// device barrier, the logit read-back AND host sampling. That hid the
	// number this engine most needs to know: decode alternates strictly
	// between GPU and host — the GPU is idle while the host samples and the
	// host is idle while the GPU runs — so the host's share of a token is
	// wasted wall clock that overlapping could recover. Splitting it names
	// that share:
	//   DecodeGPUWaitDur = CommitDeferred + SynchronizeDevice (waiting on the GPU)
	//   DecodeHostDur    = D2H of top-k + sampleFromTopK (pure host work)
	DecodeLayersDur, DecodeHeadDur, DecodeSyncDur time.Duration
	DecodeGPUWaitDur, DecodeHostDur               time.Duration
	// DecodeLMGemvDur is the LM-head GEMV alone (final norm + logits matmul),
	// split out of DecodeHeadDur so the top-k tail is visible separately.
	DecodeLMGemvDur time.Duration

	// Truncated reports, per sequence (indexed the same as the prompts/
	// results slices), whether that sequence reached maxNewTokens without
	// ever producing a stop token -- i.e. its own output was cut off by the
	// token budget rather than finishing on its own. GenerateBatched
	// already tracks this per sequence (its own `done` slice) purely to know
	// when to stop decoding; this just publishes that fact instead of
	// discarding it once decoding ends, so a caller can tell "the model said
	// everything it had" from "we ran out of budget mid-thought" -- a
	// distinction that was previously invisible above this function, all the
	// way out through Scheduler.Stats and into the agent loop, which had no
	// way to react to a generation that stopped mid-sentence.
	//
	// nil on an early-return path that never reaches the normal stats
	// assembly (an error before decoding starts) -- callers should treat a
	// missing or short entry as "unknown", not "not truncated".
	Truncated []bool

	// SpecRounds, SpecDrafted and SpecAccepted describe speculative decoding: how many
	// rows-rounds ran with speculation, how many tokens were guessed and how many of
	// those the model confirmed. All zero when speculation was off.
	SpecRounds, SpecDrafted, SpecAccepted int
	// SpecTreeRounds is how many verification passes carried a branching draft tree
	// (tree attention, see speculateTree.go) rather than chains.
	SpecTreeRounds int

	// Continuous batching (BatchedExtras.Slots): Requests is how many prompts the call took in
	// all, Slots how many ran at once, Refills how many requests entered a slot that a finished
	// request had just left, SharedPrefix the tokens of the prompt prefix every request shares
	// (prefilled once), DecodeSteps the decode rounds and DecodeRowSteps the sum of rows over
	// them (DecodeRowSteps / (DecodeSteps*Slots) is the slot occupancy).
	Requests, Slots, Refills, SharedPrefix int
	DecodeSteps, DecodeRowSteps            int
}

// TODO: add comment
func (s BatchedStats) DecodeHostShare() float64 {
	if s.DecodeDur <= 0 {
		return 0
	}
	return float64(s.DecodeHostDur) / float64(s.DecodeDur)
}

// TODO: add comment
func (s BatchedStats) PrefillTokPerSec() float64 {
	if s.PrefillDur <= 0 {
		return 0
	}
	return float64(s.PrefillTokens) / s.PrefillDur.Seconds()
}
func (s BatchedStats) DecodeTokPerSec() float64 {
	if s.DecodeDur <= 0 {
		return 0
	}
	return float64(s.DecodeTokens) / s.DecodeDur.Seconds()
}

// GenerateBatched decodes B prompts concurrently in one set of layer dispatches
// per step, amortising the ~377 MB/token Q4_K weight read across the batch.
//
// Prompts may be RAGGED (different lengths): each sequence gets its own KV
// region (graphs.Gemma4EBatchedKVLayout) and its own absolute position (a
// [B]int32 seqPos buffer bound to the batched KVStore / RoPE / flash-decode
// kernels), so sequence b decodes from position len(prompt[b])-1+step. Prefill
// runs the batched layer graph one position at a time over max(promptLen);
// a shorter sequence clamps to its last prompt token and re-touches that KV
// slot harmlessly until the lockstep catches up (no M-parallel prefill yet).
// Each decode step is ONE batched-layer ExecutePlanned + a MathEngine LM-head tail
// (final RMSNorm -> B-row logits -> GPUSampleBatch -> next-token embedding),
// all on one stream with ONE SynchronizeDevice — an earlier 1 + B blocking
// syncs/token tripped the macOS GPU watchdog on longer runs.
//
// GenerateBatched is THE decode entry point (B >= 1) — there is no
// single-sequence fallback. Sampling (temperature / top-k / top-p /
// repetition+frequency+presence penalty) runs on the device (deviceSampler.go,
// sampler_round_kernel); only an open constraint automaton (Constrainer.NeedsCandidates)
// picks on the host from the top-K candidates;
// onToken(seq, text) streams each sequence. buildBatchedLayers selects the
// per-arch graph (Gemma-4 E / Gemma-4 A-MoE / LLaMA-family); --gpu-limit-mb
// streaming (Gemma-4E), VLM visual prefixes (one image per row, or none), and
// speculative / Jacobi decode (every row guesses for itself) all run natively
// here. An unsupported arch or weight quant is a
// hard error.
//
// GenerateBatched is the plain (no BatchedExtras) form.
//
// # Correctness and the safe operating envelope
//
// The correctness bar for this function is: every sequence in a batch must
// produce EXACTLY the output it would get run alone (B==1), for any B and
// any mix of prompt lengths. modelrunner/tests/batchedOracle_test.go is that
// oracle, built and run against the real Gemma-4 E4B Q4_K_M checkpoint.
//
// Historically (before the fix landed alongside this comment) that oracle
// failed at ANY B>1 request whose prefill needed 2+ tiles (batched.go's
// runPrefillTile loop) -- a wide batch (shrunk per-sequence row ceiling) or
// a long-ish prompt, EXACTLY the "big batches and long prompts" failure
// mode this was written to fix. Root cause: the tile loop only
// synchronized the device every OTHER tile, so tile N+1's host-side H2D
// writes into the shared dSeqPos / TokenIds scratch buffers could race
// tile N's still-in-flight GPU reads of those same buffers -- a real
// host-write-vs-device-read hazard, not mere lost parallelism. Fixed by
// synchronizing after every tile (see the tile loop's own comment). B==1
// never hit it (one row's worth of GPU work per tile reliably finished
// before the host could race ahead); every B>1 multi-tile prefill had a
// real, deterministic-per-run window for it.
//
// Verified (this fix, real E4B checkpoint, greedy/no-penalty per the
// investigation's ground rule): B in {1,2,4,8,9,12,16} at a uniform
// ~220-token prompt, and B=3 at a uniform 1500-token prompt, all match
// their B==1 baseline exactly for several generated tokens (long enough to
// catch the historical corruption, which showed up in the first 1-3
// tokens; a much later, single-near-tied-digit divergence purely from
// GEMM-shape-dependent FP non-associativity is a separate, pre-existing,
// documented norm -- see runDecodeStep's own "~1-ULP" note -- not this bug).
//
// # Mixed lengths, budgets and sampling
//
// A ragged batch (short sequences alongside a much longer one) is exact too, and
// no longer pays for the difference. Two bugs made it wrong before: Gemma-4's
// KV-shared layers rotated every query by the batch's largest position instead
// of the row's own, and on hybrid (DeltaNet) models a short row sat through the
// longest row's extra prefill tiles as padding, advancing its recurrent state
// once more per tile. Padding rows now carry a negative position, which the
// attention, KV-store and DeltaNet kernels skip.
//
// Prefill runs in dispatches over only the rows that still have prompt left, as
// one contiguous run of rows (prefillSpan), so a short row costs nothing once
// its own prompt is done; callers order the rows longest first (see lengthOrder)
// so that run is always a prefix. Equal-length batches are unaffected, and a
// 455-token row beside seven 15-token rows prefills in the time of the long row
// alone rather than eight times it.
//
// Each row can carry its own token budget and sampling configuration
// (BatchedExtras.RowMaxTokens / RowConfigs) and, for vision models, its own
// image and M-RoPE positions (BatchedExtras.RowVisual). A row that reaches its
// own budget stops generating and is reported truncated; it still occupies its
// place in the remaining decode steps until the longest budget is spent.

// prefillMaxRows bounds the 2D batched-prefill tile: T positions per sequence
// per dispatch, B*T rows total.
//
// T used to be a flat 64, which is exactly one 64x64 MMA tile row — the GEMM
// had no M-dimension parallelism to work with and re-staged each weight tile
// for every 64 positions. Raising it amortises the weight tile across more
// positions; the cost is the activation pool, since every intermediate in the
// graph is [B*T x dim], which is what this ceiling caps. T itself is now
// chosen per prompt by choosePrefillTile rather than being a constant.

// TODO: add comment
func choosePrefillTile(promptLen, maxRows int) int {
	return choosePrefillTileFixed(promptLen, maxRows, 0)
}

// prefillTileForce, when positive, replaces the prefill tile GenerateBatched chooses (capped to the prompt and the row
// budget). Production leaves it at 0; it is a variable so the tests can drive a tiny model through many small tiles.
var prefillTileForce int

// choosePrefillTileFixed is choosePrefillTile for a model whose every dispatch also costs the equivalent of fixedRows
// rows of work (routed experts read once per tile): the cost of a tile count is tiles*(t+fixedRows) instead of tiles*t.
func choosePrefillTileFixed(promptLen, maxRows, fixedRows int) int {
	positions := promptLen - 1
	if positions < 1 {
		positions = 1
	}
	if maxRows < 1 {
		maxRows = 1
	}
	if maxRows < MMA_TILE_ROWS {
		return maxRows
	}
	best, bestCost := 0, 0
	for t := MMA_TILE_ROWS; t <= maxRows; t += MMA_TILE_ROWS {
		cost := ((positions + t - 1) / t) * (t + fixedRows)
		if best == 0 || cost < bestCost || (cost == bestCost && t > best) {
			best, bestCost = t, cost
		}
		if t >= positions {
			break
		}
	}
	return best
}

// RowVisual is the image content of one row of a batch: the embeddings its image
// placeholder tokens are replaced with and, for an M-RoPE model, the position of
// every prompt token on the three axes. A zero RowVisual is a text-only row.
type RowVisual struct {
	// Embeds is a device buffer of NumTokens contiguous [embDim]float32 image-patch
	// embeddings, already projected into the language model hidden space; the k-th
	// image placeholder of the row takes row k (wrapped mod NumTokens).
	Embeds    backend.DevicePtr
	NumTokens int
	// MRoPETPos, MRoPEHPos and MRoPEWPos are the per-token positions, each as long
	// as the row prompt; MRoPEPositionDelta offsets every decoded position (see
	// BatchedExtras.MRoPEPositionDelta). Empty on a row that takes plain positions.
	MRoPETPos, MRoPEHPos, MRoPEWPos []int32
	MRoPEPositionDelta              int32
}

// ropePosition is where the token at index i of the row sits on the T, H and W axis. The axes only differ inside an image; a decoded token and
// every token of a text-only row has the same position on all three.
func (v *RowVisual) ropePosition(i int) [3]int32 {
	if i < len(v.MRoPETPos) {
		return [3]int32{v.MRoPETPos[i], v.MRoPEHPos[i], v.MRoPEWPos[i]}
	}
	p := intconv.To[int32](i) + v.MRoPEPositionDelta
	return [3]int32{p, p, p}
}

// usesMRoPE reports whether any row takes M-RoPE positions.
func (e *BatchedExtras) usesMRoPE() bool {
	if len(e.MRoPETPos) > 0 {
		return true
	}
	for _, rv := range e.RowVisual {
		if len(rv.MRoPETPos) > 0 {
			return true
		}
	}
	return false
}

// isMediaToken reports whether t is a placeholder whose embedding is spliced
// from VisualEmbeds (ImageTokenID or any of MediaTokenIDs).
func (e *BatchedExtras) isMediaToken(t int32) bool {
	if e.ImageTokenID >= 0 && t == e.ImageTokenID {
		return true
	}
	for _, id := range e.MediaTokenIDs {
		if id >= 0 && t == id {
			return true
		}
	}
	return false
}

// hasMediaTokens reports whether any placeholder token id is configured.
func (e *BatchedExtras) hasMediaTokens() bool {
	if e.ImageTokenID >= 0 {
		return true
	}
	for _, id := range e.MediaTokenIDs {
		if id >= 0 {
			return true
		}
	}
	return false
}

// mediaRowIndex maps every prompt position to the row of the row's media
// embedding stream it takes, or -1 for an ordinary token. The k-th placeholder
// (ImageTokenID or any MediaTokenIDs entry) in PROMPT ORDER takes row k, so a
// prompt that interleaves image and audio blocks consumes a stream whose rows
// were concatenated in that same order. enabled is false for a row without
// media embeddings (every position is then -1).
func (e *BatchedExtras) mediaRowIndex(prompt []int32, enabled bool) []int {
	idx := make([]int, len(prompt))
	k := 0
	for pos, t := range prompt {
		if enabled && e.isMediaToken(t) {
			idx[pos] = k
			k++
		} else {
			idx[pos] = -1
		}
	}
	return idx
}

// mediaCacheKey is the prompt as the prefix cache and the chunk store key it: every media placeholder is replaced by a
// negative id hashed from the embedding row it takes (embeds holds the row's NumTokens rows of embDim float32 values,
// patchAt comes from mediaRowIndex) and, on an M-RoPE row, from its three positions. A placeholder id is the same for
// every image, so keying by it would hand one image's KV to another; the hash makes two prefixes match only when
// what the model reads at every position is the same. Real token ids are never negative, so a hashed placeholder
// never matches a token.
func mediaCacheKey(prompt []int32, patchAt []int, embeds []byte, embDim int, rv RowVisual) []int32 {
	key := append([]int32(nil), prompt...)
	rowBytes := embDim * 4
	n := len(embeds) / max(rowBytes, 1)
	if n == 0 {
		return key
	}
	var pos [12]byte
	for i, k := range patchAt {
		if k < 0 {
			continue
		}
		h := fnv.New64a()
		r := k % n
		_, _ = h.Write(embeds[r*rowBytes : (r+1)*rowBytes])
		if i < len(rv.MRoPETPos) {
			binary.LittleEndian.PutUint32(pos[0:], uint32(rv.MRoPETPos[i]))
			binary.LittleEndian.PutUint32(pos[4:], uint32(rv.MRoPEHPos[i]))
			binary.LittleEndian.PutUint32(pos[8:], uint32(rv.MRoPEWPos[i]))
			_, _ = h.Write(pos[:])
		}
		key[i] = -1 - int32(h.Sum64()&0x7ffffffe)
	}
	return key
}

// denseTileFixedRows is the per-tile price of a dense model in row equivalents: every prefill dispatch re-reads all weights and launches every layer's kernels,
// whatever its row count. Measured on Gemma-4-E4B (3354-token prompt, RX 9070 XT): 64-row tiles 4886 ms, 128 2739, 256 1687, 384 1409, 512 1281 -- a straight line
// of about 79 ms + 0.2 ms/row per tile = 390 rows; SmolVLM-256M: 20 ms + 0.017 ms/row (more than 1000 rows). With the old price 0 the least-padding rule picked a
// 64-row tile for prompts whose length makes 64 pad least (3354 to 3391 tokens), 3.8x (Gemma) to 6x (SmolVLM) slower than 512-row tiles.
const denseTileFixedRows = 384

// denseTileMaxRows caps the dense prefill tile at 512 rows (768 and 2048 rows gain nothing on Gemma-4-E4B: 1174 / 1196 ms against 1247 ms at 512). Exclusive-window A/B on a 3326-token
// prompt, 35 repetitions each, spread < 1 %: 256-row tiles 1.50 s, 512-row tiles 1.258 s (-16 %). The cap was 256 for a while as a hedge against a sporadic all-NaN attention mass
// (baseline/AttnEngine-report.md D); tile size is not a demonstrated trigger (baseline/Speed-report.md step 0: ~1800 measurements at 512 rows without a single event, one event seen earlier at 256).
const denseTileMaxRows = 512

// layerPrograms are the compiled layers of one dispatch shape.
type layerPrograms struct {
	pieces  []programPiece           // all layers in one program (see expertStore.splitRoutes)
	layered *gengine.LayeredPrograms // instead of it: one program per layer application, for a model streamed layer by layer
	layers  [][]programPiece         // the pieces of layered.Layers
}

// shiftPtr is p from a byte offset on; nil stays nil.
func shiftPtr(p backend.DevicePtr, by int64) backend.DevicePtr {
	if p == nil || by == 0 {
		return p
	}
	return p.Offset(by, p.Size()-by)
}

// graphBuildMu guards the process-wide build flags of graphs and blocks (KVQuantizedBuild, UseMRoPE, the attention tap ...): models that answer at the same time build
// their graphs one after another.
var graphBuildMu sync.Mutex
