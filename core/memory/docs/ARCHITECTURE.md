# Memory architecture (state after W9 of memory V2, 2026-10-27)

What the memory is, how the parts fit, which rules keep them apart and what must be measured. The reference tables (CLI, eval suites, environment variables, learning loop) are in `../README.md`;
the format store/2 is described in `../store/doc.go`; phase reports with numbers are `../../../baseline/W*-report.md`.

## 1. What it is

An endless conversation stream per user plus a shared global corpus (documents, code), stored as token blocks of 128 tokens with provenance, and an emergent structure over them (units found
from the content, an affinity graph with learned channel weights, hierarchical summaries). A question is answered by retrieving blocks and showing them to the model as TEXT. Because the reader is text, it works with
every model (Gemma, LLaMA family, Qwen, Flint, vision/audio backbones), uses the prefix cache and needs nothing from the model's attention. There is exactly one path for each concern:

| concern | the one path |
|---|---|
| reading | `caller`: BM25 of every visible scope + emergent structure + second hop, fused by reciprocal rank; shown as excerpt windows, notes block, mental map, summaries |
| writing | `filler`: turn layout, 128-token blocks, document weave, bulk ingest, sharing; commit through `store.Writer` |
| storage | `store/2`: WAL + immutable lsm runs, epochs, snapshots, exact rollback; the only format, no converter |
| speculation | brain draft: `gpuer/core/spec/draftindex` (suffix automaton over the stored streams, one tenant per scope, built lazily) + tree verification `gpuer/core/spec/tree`; `--speculative off\|auto\|brain\|jacobi` |
| learning | outcome log -> affinity weights; learning cycle with frozen real-data monitors and a statistical gate; no synthetic data |
| evaluation | `core/memory/eval`: seven suites with thresholds as data |

## 2. Import graph

```
                      cmd/runner/cmd ──(Register, Host)──> memory/cli ──┐
                                                                         v
   core/memory/eval ────────────────────────────────────────────────────> core/memory/brain ──> core/modalities/llm ──> gpuer
        │                                                                │
        │          ┌───────────────┬───────────────┬───────────────┐    │
        └────────> │    filler     │    caller     │    worker     │ <──┘      (parts never import each other,
                   └───────┬───────┴───────┬───────┴───────┬───────┘            nor llm, brain, cli, eval)
                           v               v               v
                         core/memory/store  (principals, store/2 engine, structure, Writer/Snapshot/Maintenance)
                           │
                           v
                       core/memory/models (leaf: types, WAL codec, FORMAT)  ──>  gpuer/{storage/{lsm,page,seglog}, agg, graph/affinity, learn/gate, stats, spec, vec, fp16}
```

`core/modalities/llm` imports no memory package; the brain implements the model-bound interfaces (`Encoder`, `Detokenizer`, `Tokenizer`, `Generator`, `Replayer`, `AdapterSlots`) and passes the draft provider and
the adapter slots to llm through exported fields. `trainer` imports no memory package. `gpuer` imports nothing from modelrunner. All of this is enforced by tests (`../depguard_test.go`, `gpuer/depguard`).

## 3. Data flow

- **Write.** `brain.Endless` activates a user (`store.Manager` -> `store.Memory`), the turn text goes through `filler.Session.AppendTurn`: layout -> tokens -> blocks of 128 -> `Writer.Begin/Block/Mark/Commit`.
  Commit appends one WAL record (<= 1024 tokens, fsync), then applies it to the tail and the structure (segmenter -> units -> affinity rows); the epoch becomes visible afterwards. `Seal` moves the tail into an immutable run.
- **Read.** `caller.Caller.Retrieve` takes a `Snapshot` (pinned runs + tail at an epoch), asks BM25 in every scope the request may see (ACL by `Context`), the structure index (seeds, spreading), fuses by reciprocal rank,
  adds the second hop, and `present.go` renders windows / notes / map / summaries. Questions that ask for an aggregate (counts, sizes, what a directory names, titles, definition sites, dates, averages, patterns over time) get the exact
  figures as **question cards** (`ask.go`, `ask_stream.go`) from the source cards and turn facts of the store (`store/cards.go`, `store/turnfacts.go`), written incrementally at ingest / turn time; they stand last in the notes block. The turn writes one outcome record (blocks shown, subset used).
- **Draft.** `caller.Drafter` builds the draft index of a tenant from the stored token logs at the first request, then follows the streams incrementally; the llm runner asks `DraftMatch` for a continuation tree and
  verifies it in one pass with tree attention (`gpuer/core/spec/tree`, `KVTreeCompact`). The output is identical to plain decoding (greedy).
- **Learn.** `worker.ApplyOutcomes` folds new outcome records into the affinity weights (watermark, O(new)); `worker.Cycle` builds a training set from real traces and units, the trainer process fits a candidate, frozen
  monitors M1-M6 and `gpuer/core/learn/gate` decide; the adapter registry keeps checkpoints per principal, rollback stages undo adapters, logs and the derived structure together with the store.
- **Maintain.** Idle summaries, compaction (`Maintenance.Compact`), `GC` of unpinned runs, crash-safe rollback (`models.RollbackSpec`: to epoch / time / contributor; tombstones + structure generation).

## 4. Isolation and provenance

Principals are `global`, `user:<id>`, `group:<id>` with roles (reader / writer / admin) and a training flag; a request sees only the scopes its user may read right now. Every block carries (epoch, member, source, time);
rollback and deletion work on that provenance and are exact (no derived artefact keeps a pointer to a removed block: `ForgetSink`). The recall suite checks isolation (0 leaks).

## 5. Measurement goals (the acceptance targets, `memory eval`)

| id | suite | goal |
|---|---|---|
| R1 | `scale` | open 10 M tokens <= 2 s; RAM <= 1 B/token (without structure; structure 40 B/token goal); ingest >= 3.1k tok/s; disk <= 25 B/token; 0 crash/kill failures |
| R1 | `recall` | needle >= 7/8, global >= 20/20, isolation 3/3 with 0 leaks (Gemma-4-E4B) |
| R2 | `overview` | deps >= .5, size >= .8, doc-of-title >= .7, define >= .8, dilution >= -.05, answerable >= .55 |
| R2 | `general` | the same questions on a non-Go polyglot corpus: at least half of the main targets (deps .25, size .4, doc-of-title .35, define .4) |
| R3 | `tools` | valid call >= 89/90 and >= off - 1 point, args >= 70/90, knowledge >= 28/40 |
| R3/R5 | `learn` | gain >= 5 items, p < .05 beyond seed noise, n >= 100, otherwise "no gain" |
| X | `spec` | greedy answers identical (12/12), brain draft not slower than plain decoding |
| G | `fluency` | Gemma 4: "What is the capital of France?" -> fluent English with Paris (AGENTS.md section 5); LLaMA-family smoke test (section 6) |

Greedy output of Gemma / SmolVLM / Bonsai must be byte-identical across phases that do not touch the text path (`baseline/greedy_*.log`).

## 6. Where things are

| need | look at |
|---|---|
| file format, epochs, snapshots | `../store/doc.go`, `../store/cs_*.go`, `../models/wal.go`, `../../../plans/memory-v2-store-design.md` |
| retrieval and prompt text | `../caller/retrieve.go`, `../caller/present.go` |
| question cards (aggregates, time axis) | `../caller/ask.go`, `../caller/ask_stream.go`, `../store/cards.go`, `../store/turnfacts.go` |
| write layout | `../filler/` |
| learning loop | `../worker/{affinity,cycle,traces,tasks,training,learnworker}.go`, `../store/{outcomes,learn}.go` |
| rollback | `../store/rollback.go`, `../worker/rollback.go`, `../store/memory_revert.go` |
| draft | `../caller/draft.go`, `../brain/memory_brain_draft.go`, `gpuer/core/spec/{draftindex,tree}`, `core/modalities/llm/speculate_brain.go` |
| acceptance and CLI | `../eval/`, `../cli/` |
| offline experiments (no model) | `../internal/p2b` (P2b harness: heads, pages, ablations), `../internal/cmd/{blockeval,structlayer,diarygen}` |

## 7. History

The design documents of the paths that were removed (scopes and speed of the IVF/shard store, far-field attention and the structured memory benchmark, weight-derived drafting, the reader adapter and the old
consolidation, principals and monitors of the first loop, memory for all models) and the old memgraph README are archived in `_quarantine/archived-V2/W8/modelrunner/memory/docs/`; their measurements are the
reason for several decisions above (text reader for every model, no KV-side reader, one draft path) but they describe code that no longer exists. The phase reports W1-W8 in `baseline/` list what was removed when.

## 8. W10: the real adapter cycle (the evidence-ensemble decoding of W10 was removed in W31: not better, see the report; code in _quarantine/cleanup-2026-10-30/05_ensemble.tar.gz) (`../../../baseline/W10-report.md`)

- **Real adapter cycle**: `memory learn collect` (usage phase on disk: verified tool tasks -> outcome log + golden log), `memory learn cycle` (trainer process on the GPU, frozen real-data monitors, gate), `eval --suite learn --adapter-from DIR --adapter-extra-rank N`
  (AdapterOff arm through the same pool: `Env.AdapterDir/AdapterOff`). New suite `noevidence`.

## 9. W11: paraphrase suite (the anti-copy, FLARE and coverage arms were removed in W31)

The arms `--mem-anticopy` (llm/anticopy.go, ban list in the sampler's history window), `--mem-flare` (brain/flare.go, caller/followup.go, caller/sentences.go,
worker/flare_tune.go, `memory learn flare`, the device `llm.TokenConfidence` trace) and `--mem-select cover` (caller/cover.go) brought no paired gain
(`../../../baseline/W11-report.md`) and are gone; archive `_quarantine/cleanup-2026-10-30/06_anticopy-flare-cover.tar.gz`. Passage choice is the top-k excerpts by rank.

- **Suite `paraphrase`** (`eval/paraphrase.go`): facts stated + tokens/s for "in your own words" summaries of generated reference sheets.

## 10. W13: the two-scale memory head (`../../../baseline/W13-report.md`, contract `memory-head-contract.md`)

- **What**: a head between the LM head and the sampler that changes the frozen model's next-token distribution from stored places (key = head input at a position, value = the next token), with no training: `p'(t) = (c0 p + gE R + gC/n N) / (c0 + gE Ze + gC N0/n)`,
  `c0 = kappa / (1 - max p + eps)`; exact scale (brute-force kernel over the keys, GPU) + coarse scale (random-feature histogram sums, a retractable commutative monoid) in ONE operator, strength from the evidence and the model's certainty, no quote/paraphrase switch.
  Contract `backend.MemoryHead` (`gpuer/backend/memhead.go`), instance `gpuer/core/memhead.TwoScale`, kernels `memhead_{scatter,dict_add,mix}_kernel` (ROCm + CPU twin; CUDA mirror uncompiled; Metal reports the missing kernels).
- **Wiring** (2026-10-31): write = `PrefillSink` tap inside `headstore.Sync`, called by the miner's graph indexer only (`miner/kb/headidx`, atoms by content hash; no ingest path of the brain any more), read = `BatchedExtras.MemHead` applied to every decode / verification / tree row after the LM head (`llm/batched.go`, `llm/memhead.go`); update/revert = `Retract`/`Restore` by atom tag;
- **Text store** (2026-11-01): the brain's text store (blocks, BlockIndex, postings) is fed by `Endless.SyncAtoms(scopes, want)` only, the same hash-difference shape as `headstore.Sync(want)`; the miner's catalog is the feeder (`miner-cli kb memory sync`), `modelrunner` imports the miner nowhere.
  persistence `<knowledge>/memhead/{head.bin,atoms.json,params.json}` (live places only). Flag `--mem-head-store DIR`, default **off**; with it off every call is byte-identical (`baseline/hv_w13.sh`).
- **Status**: measured and NOT made the default (no suite gain over cards + retrieval, capacity and speed limits, no online learning of the scalars); numbers and reasons in the W13 report.
