# Memory head: contract and state (W13, 2026-10-28)

Status: BUILT; since 2026-10-31 the head is fed by ONE road, the miner's graph (`miner index --head-model`, `miner/kb/headidx` -> `memory/headstore.Sync`, atoms by content hash, section 8 of `plans/knowledge-workspace.md`; `baseline/Memgraph-miner-report.md`); the runtime reads it with `--mem-head-store <knowledge>/memhead`, default **OFF** (the former write path `memory ingest --mem-head` / `docs.json` is gone) (see `baseline/W13-report.md` for why it is not the default and what was measured). Contract: `gpuer/backend/memhead.go`
(`MemoryHead`, `PrefillSink`, `MemHeadOps`). Implementation: `gpuer/core/memhead` (`TwoScale`). Kernels: `memhead_scatter_kernel`, `memhead_dict_add_kernel`, `memhead_mix_kernel`
(`gpuer/platform/rocm/shaders/memhead.hip`, CUDA mirror `cuda/shaders/memhead.cu` uncompiled, CPU twin `cpu/math/kernels_memhead.go`; Metal has none and reports it).
Model side: `core/modalities/llm/memhead.go` (`HeadInfo`, `prefillSinkTile`, `BatchedExtras.MemHead` / `PrefillSink`). Store side: `core/memory/headstore` (the persistent store and the only writer: Sync(atoms by hash), table atom hash -> tag, live-only files); brain side: `core/memory/brain/memhead.go` (read only, flag `--mem-head-store`).
History: W12 (`baseline/W12-report.md`) rejected random features + unembedding values + hidden-space addition + Z gate; the two-scale head below is its recommended successor.

## What a head is

A head sits between the LM head and the sampler. It reads the head input `h` (final norm, plus the Hadamard rotation of Hadamard checkpoints) of `m` rows and the model's logits of the same rows
and, where the store holds evidence, replaces the logits of the row by `log p'`. It never touches weights, KV or the sampler. It is ONE operator: **there is no mode switch** (quote /
paraphrase / fact). How strongly it acts follows from the evidence of the row and from the model's own certainty. `Apply` is a pure function of `(store, h, logits)` and changes no store
state, so every row of a decode step, of a speculative verification tile and of a draft tree is corrected independently, and speculation stays lossless against the corrected distribution
(`core/modalities/llm/memhead_flint_test.go`: chains and forced trees give the stream of plain decoding with the same head). A row without evidence is left untouched, bit for bit, and a head
without places is the identity (a store with places that are all retracted too).

```go
type MemoryHead interface {
	Fingerprint() [32]byte                                                    // everything that makes two heads addable
	Write(ctx DriverContext, b MemHeadBatch, tag uint64, sign int8) error      // +1 add under tag; -1 = Retract(tag)
	Retract(ctx DriverContext, tag uint64) error                               // exact: takes the places of a tag out of BOTH scales
	Restore(ctx DriverContext, tag uint64) error                               // brings them back (no recomputation of keys)
	Apply(ctx DriverContext, h, logits DevicePtr, m, vocab int) error          // logits [m,vocab] -> log p' where there is evidence
	Merge(ctx DriverContext, other MemoryHead) error                           // commutative, associative; refuses another fingerprint / duplicate tags
	Len() (places, bytes int64)
	Marshal(w io.Writer) error; Unmarshal(ctx DriverContext, r io.Reader) error // keys + tokens + tags + scalars; the sums are rebuilt on load
	Close() error
}
type PrefillSink interface { Prefill(ctx DriverContext, h DevicePtr, rows, d int, seq []int, pos, tok []int32) error } // BatchedExtras.PrefillSink: the write tap
```

## The TwoScale instance (one set of places, two scales, one formula)

A **place** is (key = unit, centred head input at a position; value = the token that followed). The centring vector is the mean of the first written batch (frozen, part of the fingerprint).

- exact scale: kernel `exp(kbE (cos - 1))` by brute force over the stored keys on the device (matmul tile + `memhead_scatter_kernel`): `R(t)` = kernel mass of the places followed by `t`,
  `Ze` = total mass (Ze = 1 is one exact match). Values are token histograms (kNN-LM), not averaged unembedding rows.
- coarse scale: diffuse kernel `exp(kbC (cos - 1))` (kbC = 2) by positive random features `phi` (Dp = 4096): `S[tok] = sum phi(k_i)` over the places followed by `tok`, `S[0] = sum phi(k_i)`
  (`memhead_dict_add_kernel`, atomics: the sums commute). `N(t) = phi(q) . S[tok]`, `N0 = phi(q) . S[0]`. A commutative monoid: summable, exactly retractable, per page / community aggregable,
  constant size in the tokens of the dictionary. Mean density `N0 / n` is its evidence.
- one formula (`memhead_mix_kernel`, one block per row):

```
p'(t) = ( c0 p(t) + gE R(t) + (gC / n) N(t) ) / ( c0 + gE Ze + gC N0 / n ),      c0 = kappa / (1 - max_t p(t) + eps)
```

`p` is the model's softmax (with its final logit softcap), `n` the live places. The memory enters as **pseudocounts** next to the model's own pseudocount `c0`, which grows with the model's
certainty: `Ze = N0 = 0` leaves the row untouched, `max p -> 1` makes `c0` large and leaves the model (almost) alone, strong exact evidence (`gE Ze >> c0`) overrides it. There is no
quote/paraphrase switch: a place that matches exactly dominates (Ze ~ 1), a diffuse topical match only shades the distribution (N0 / n small). Parameters (all scalars, `memhead.Params`):
`kbE` (sharpness, geometry of the model's head input: 16 for Gemma-4-E4B, 32 for SmolVLM in the measurements), `gE`, `gC`, `kappa`, `eps` (fixed 0.02); `kbC`, `Dp`, seed are the fingerprint.
They are searched on held-out real documents under two protective constraints (foreign control: own part removed must not be worse than the model alone; tokens the model is nearly sure
of, max p > 0.9, must not get worse by more than 0.003 nats) and are read from `<dir>/memhead/params.json` when present. Learning them online from the result log through the
existing learning gate is NOT built (gap, see the W13 report).

## Invariants (tested with float64 oracles: `gpuer/tests/shaders/memhead_test.go`, ROCm + CPU)

1. Empty store (or all tags retracted): `Apply` leaves the logits bit-identical; with `--mem-head off` nothing runs and the greedy streams are byte-identical (`baseline/hv_w13.sh`).
2. `Retract(tag)` then `Restore(tag)` returns the same distribution (E2: relative difference of P 0 on Gemma, 5e-7 on SmolVLM; 500 cycles = 1000 operations: L1 distance of the full
   next-token distribution 6e-8 / 2e-7).
3. `Merge` equals the store written with the same places in any order (float tolerance); another fingerprint or a duplicate tag is refused.
4. `Marshal` / `Unmarshal` round trip reproduces the distribution.
5. Production `Apply` equals the closed form of the formula at the target token to 2e-4 nats of the document mean on real states (W13 E1 production check).
6. Every report of a gain carries the control "own part removed" (`Retract` of the document's tags).
7. Heads are per memory directory (`<dir>/memhead/`); a head never reads another directory's store.

## Where it plugs in

- Write: `Endless.IngestGlobal / IngestPrincipal` store the documents (tokens only) and then, with the head attached, run every document through the model in chunks of <= `ChunkTokens`
  tokens, each in a fresh context, and the prefill tap (`BatchedExtras.PrefillSink`) delivers the head inputs; tag = hash(document id, chunk index, version). Re-ingesting a document
  retracts its old chunks first (replace = `Retract` + `Write`, about 0.15-0.8 s per changed chunk of 400-650 tokens on Gemma, effective at the next read). `ForgetMemHeadSource` /
  `RestoreMemHeadSource` take a document back and return it. Stream turns (`Chat`) and `IngestOwn` are NOT written to the head (gap).
- Read: `BatchedExtras.MemHead` = the head; `GenerateBatched` calls `Apply` on `dNormBuf -> dLogits` right after the LM head matmul for every row of the tile (decode, verification,
  tree nodes).
- Capacity: `(Dim + 2) * 4` bytes per place on the device (10 KB for Gemma-4-E4B, 2.3 KB for SmolVLM): `brain.MemHeadMaxPlaces` = 400000 places; further chunks are left out with a note.
  Exact brute force reads all keys per step; 10M stored tokens need candidate preselection (suffix index / graph) or host-resident compressed keys: NOT built.

## Exchangeability

The runtime sees only `backend.MemoryHead`, `PrefillSink` and `HeadInfo`; another instance (exact only, coarse only, a learned head) replaces `memhead.TwoScale` by constructing it in
`brain.attachMemHead`. The ablation arms of the W13 evaluation (prior only, coarse only, exact only) are the same code with `gE = 0` / `gC = 0`.
