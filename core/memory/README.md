# modelrunner/memory

The long-term memory of modelrunner: an endless per-user conversation stream plus a shared global corpus, retrieved as TEXT and shown to any model (Gemma, LLaMA family,
Qwen, Flint, ...). State after W9 of memory V2 (2026-10-27). Plan: `../../plans/memory-v2-master.md`; progress and phase reports: `../../REFACTORING-PROGRESS.md`,
`../../baseline/W*-report.md`. The overview with the data flow, the import graph and the measurement goals is `docs/ARCHITECTURE.md`; this file is the map and the reference tables.

ONE reader (the text reader: BM25 + emergent structure + second hop, fused by reciprocal rank, shown as excerpts / notes / map / summaries; works with every model and the prefix cache), ONE
speculative path (the brain draft, `--speculative brain`: `gpuer/core/spec/draftindex` over the stored streams + verification by `gpuer/core/spec/tree`, model independent), ONE storage format (`store/2`)
and ONE learning loop (from real use only). There are no fallback switches and no second implementation of any of them.

## Tree

```
memory/
  models/          value types, the WAL record codec, FORMAT (leaf: stdlib + gpuer)
  store/           the ONE memory package: principals/scopes/ACL/rollback, store/2 engine (WAL + lsm runs), emergent structure, Writer/Snapshot/Maintenance,
                   outcome log, affinity learning, tokenizer + segmenter
  filler/          WRITE side: turn layout, 128-token blocks, document weave, bulk ingest, sharing
  caller/          READ side: retrieval, presentation (notes, map, summaries, question cards), draft source, outcome records
  worker/          background and maintenance work: idle summaries + compaction, learning cycle, monitors M1-M6, exchange/golden log, adapter registry, rollback stages
  brain/           the Endless turn loop, the implementations of the model interfaces, the wiring of filler/caller/worker (may import core/modalities/llm)
  cli/             `runner memory ...` (eight commands; may import brain, llm, cobra)
  eval/            the ONE evaluation frame (eight suites; may import brain, llm)
  internal/        p2b (offline P2b harness) + p2b/layer (structure-layer prototype), cmd/{blockeval,diarygen,structlayer} offline tools
  docs/            ARCHITECTURE.md (overview), README.md (index)
  depguard_test.go the import rules below, as tests
```

## Import rules (enforced by `depguard_test.go`)

Run `cd modelrunner && go test -timeout 120s -count=1 -run Depguard ./memory/`.

- `models` is a LEAF: standard library + gpuer only.
- `store` imports `models` + gpuer + stdlib only (`TestDepguardStoreHome`). The directories `core/**` and `filler/{emergent,segment,ingest}` do not exist.
- `filler`, `caller`, `worker` import only gpuer, `models`, `store` and the stdlib; never each other, never `core/modalities/llm`, `brain`, `cli`, `eval`, `internal` (`TestDepguardMemoryBoundaries`, `TestDepguardFillerCallerHome`).
- `brain`, `cli`, `eval` may import every part and `core/modalities/llm` (the runtime), never `cmd/...`; `brain` is imported only by `cli` and `eval` (`TestDepguardBrainHome`); `eval` stays one package (`TestDepguardEvalFrame`).
- `cli` never imports `cmd/runner/cmd`; the command package reaches it through `cli.Register(root, Host)` and the `cli.Host` interface (`cmd/runner/cmd/hostcli.go`); only `cmd/runner/cmd` imports `cli` (`TestDepguardCliHome`).
- `internal/p2b/layer` is a leaf (stdlib, gpuer, `models`; `TestDepguardLeafPackages`, `TestDepguardModelsHome` keeps moved types out of `store`). The learning loop has no synthetic source and the tree has no synthetic world (`TestDepguardLearningHasNoSyntheticSource`, `TestDepguardWorkerHome`).
- `gpuer/**` never imports modelrunner (`gpuer/depguard`); `trainer` imports no memory package (`TestDepguardTrainer`).
- `core/modalities/llm` imports NO memory package (`llmMayImport` is empty; fixtures: `core/modalities/llm/llmtest`; `TestDepguardLlmDirection`). Direction: `core/memory/brain -> core/modalities/llm -> gpuer`; llm never knows the brain.

## Hooks between `core/modalities/llm` and `core/memory/brain`

There is no registration machinery; the brain creates the llm objects and passes them through exported fields/methods:

| Hook | Defined in llm | Used/implemented by brain |
|---|---|---|
| Draft provider (`--speculative brain`) | `BrainDrafter`, `ModelRunner.AttachBrain` (`speculate_brain.go`) | `*brain.Endless` (`DraftMatch`), `EnableDrafting` calls `AttachBrain` |
| Prefix-cache checkpoint | `BatchedExtras.CheckpointAt` / `ExactCheckpoints` | text turn sets them per call (`GenerateBatched`) |
| Adapter slots | `AdapterSlots`, `AdapterTarget`, `NewAdapterSlotsFor`, `AdapterSource` (`brain_adapter.go`) | `worker.AdapterRegistry` implements `AdapterSource`; `Endless.AttachAdapters` |

## Question cards (W9: exact overview answers, `caller/ask.go`, `caller/ask_stream.go`, `store/cards.go`, `store/turnfacts.go`)

Some questions ask for an aggregate over many sources ("how many files are in D", "which other directories does D name", "which document has the title T", "where is X defined", "the test file of F") or over time ("what did I rate on June 20", "on how many days in 2022 ...", "my average in March", "when do I tend to ..."). No retrieved excerpt holds such an answer. The write side keeps
incremental aggregates, the read side recognises WHAT is asked and WHICH stored things the question names (from key words and the form of the words: a path, a file name, a quoted title, an identifier, a date) and puts the exact
aggregates as a few lines of text LAST in the notes block (closest to the question; the model copies them). Nothing knows a language, a repository layout or a file name; the same code serves code, documents, notes and a diary.

- **Source cards** (`store/cards.go`): one card per ingested document, written by the ingest hook next to the titles file (`cards.dat`, `global-cards.dat`; crc-framed records with a sync marker, a torn record is skipped; read only when the first overview question
  comes, so the open heap per token does not change): size (bytes, lines, tokens, write time), the first lines and the lines standing alone near the top (title index), the path-like and dotted names the text mentions (mention graph, relative
  references resolve from the directory of the source), and a table of salient words (FNV-32a hash, count, count behind a qualifier `x.Name`, count as first word of a line). `CardIndex` answers `Dir` (exact counts of the LIVE sources: directly in it, by type, subtree),
  `Out` (which other directories a subtree names; only the dominant kind of source speaks for it; references with more path in front than the directory has, and relative imports, rank first), `Titles`, `Where`/`Mentions` (the file that declares a name: first-word-of-line, then unqualified, then count, family
  primary first), `ResolveSource`/`Named`. Liveness is the content store's (`csView.sourceLive`): forgetting or replacing a source changes the answers at once, no rebuild.
- **Turn facts** (`store/turnfacts.go`): over `Stream.Turns`, extended turn by turn: the date a turn names in its first line (English/German month names, ISO, dotted), every number followed by a word or by `out of N` (label, value, clause), an inverted word index.
  Queries: entries of a day, labels per period (count, average, min, max), `CountWhere`, `ByMonth`, `ByWeekday`, `WordTurns`, calendar cells and words that go with a clearly lower value (z >= 3.3).
- **Rendering** (`caller/ask.go`): `parseAsk` (count / size / deps / where / title / callers / when; paths, file names, quoted titles, identifiers), `QuestionCards`, `CardsFor`; `StreamCards` for histories. `Recall.Cards` is set by `Retrieve`, `Relevant` is true when a card exists,
  `Notes` appends it after the excerpts.
- Offline measurement without a model: `eval/cards_offline_test.go` (`TestCardsAnswerOverviewQuestions`, `...ToolTasks`, `...TheSecondCorpus`), `eval/cards_diary_test.go`.

## Paraphrase suite (W11; the three W11 arms were removed in W31)

The W11 arms anti-copy (`--mem-anticopy`), active retrieval / FLARE (`--mem-flare`) and coverage selection (`--mem-select cover`, `--mem-window`) brought no
paired gain (measurements in `../../baseline/W11-report.md`) and were removed in W31 (archive `_quarantine/cleanup-2026-10-30/06_anticopy-flare-cover.tar.gz`).
Passage choice is the top-k excerpts by rank, the only behaviour.

- **Paraphrase suite** (`runner memory eval --suite paraphrase`, `eval/paraphrase.go`): 120 reference sheets ingested (six facts each), 40 questions, each asked "in your own words" (`asked`) and plainly (`plain`); per answer the facts stated, tokens/s and seconds per answer. The verbatim-copy measurement (`eval/copy.go`, curve over a cap L) went with the anti-copy arm.


## Memory head (W13; since 2026-10-31 written ONLY by the miner's library API (miner/kb/headidx) from the miner's atoms; no command writes it for now, read with `--mem-head-store <knowledge>/memhead`, default **off**; `docs/memory-head-contract.md`, measurements in `../../baseline/W13-report.md`)

A head between the LM head and the sampler that corrects the frozen model's next-token distribution from stored PLACES (head input at a position -> the token that followed), on the device, without training;
documents are added, replaced and taken back at any time (`Retract`/`Restore` per chunk tag). One operator with two scales over the same places (exact brute-force kernel + coarse random-feature histogram sums) and one formula
`p' = (c0 p + gE R + gC/n N) / (c0 + gE Ze + gC N0/n)`, `c0 = kappa/(1 - max p + eps)`: the strength follows from the evidence (kernel masses) and the model's certainty, there is no quote/paraphrase mode. the miner library (headidx) writes it
(every atom of a head-flagged folder is run through the model; <= 400000 places, `headstore.MaxPlaces`), `chat` / `eval` with `--mem-head-store` read it. Code: `gpuer/core/memhead`, `gpuer/backend/memhead.go`, kernels `memhead_*_kernel`,
`core/modalities/llm/memhead.go`, `core/memory/headstore` (store + Sync), `brain/memhead.go` (read side). Tests: `gpuer/tests/shaders/memhead_test.go` (float64 oracle, ROCm + CPU), `core/modalities/llm/memhead_flint_test.go` (identity, retract, lossless speculation/trees).

## The store (`store/2`, the only format)

A memory directory (global `global/`, person `users/<tag>/`, group `groups/<tag>/`; the manager root holds `FORMAT` and the administration files) contains
`FORMAT` (`gpuer-memory store/2 tokenizer=<fp> dim=<d>`; a directory without it is refused with a `*models.FormatError`, there is no reader for older layouts and no converter), `LOCK` (exclusive
process lock), `CURRENT` + `manifest-N.json` and `runs/<id>/` (`gpuer/storage/lsm`: immutable runs of blocks, meta with a folded aggregate head, postings, provenance, tombstones, words, word stream, units,
graph rows, hierarchy, checkpoint; pages by `gpuer/storage/page` with a head region and a CRC per page) and `wal/*.seg` (`gpuer/storage/seglog`, one record per batch of at most 1024 tokens, fsync per commit).
`Writer.Commit` = WAL append, then apply; the visible epoch advances only afterwards. `Seal` = rotate the WAL, write the run, ONE manifest edit, truncate the WAL. `Snapshot` pins runs (lease) and the tail by epoch.
`Maintenance.Compact` (k-way merge; tombstoned blocks leave the disk), `GC`, `Revert` (tombstone + structure generation dropped). Open = manifest + resident tables + WAL tail (no token is read):
10 M tokens in 0.33 s with structure; 4.2 B/token on disk (content only), 23.1 B/token with structure. Details: `store/doc.go`, `../../baseline/W4c-report.md`, `../../plans/memory-v2-store-design.md`.

Access to the structure index is ONLY through `Writer` (exclusive lease), `Snapshot` (read view) and `Maintenance` (`store/memory_access.go`). The WAL record codec and its golden files are `models/wal.go`
and `models/testdata/wal/`.

## The CLI (`memory/cli`, eight commands)

One Go package `cli`; `Register(root *cobra.Command, h Host)` attaches `memory` with SEVEN commands (one file each). `host.go` is the one place of the shared options: ONE option type and ONE helper per
shared flag (`bindDir`, `bindUser`, `bindPrincipal`, `bindTurn`, `bindModelPool`, `bindGate`, `bindTrainer`), so the same flag has the same name, type, default and help text in every command that has it
(`TestSharedFlagsAreOneFlag`). Shared flag names: `--dir` (the memory directory), `--user`, `--principal` (user:<id> or group:<id>), `--model` / `--platform` (the runner's global flags), the turn knobs
`--mem-admit --mem-recall --mem-summaries --mem-map --mem-struct --mem-hot --no-admit --no-think --speculative --draft-tokens`. `--speculative` knows `off | auto | brain | jacobi` (`auto` = plain decoding).

| command | does |
|---|---|
| `chat` | the user's endless conversation (`--user`, `--with` groups, `--share-to`, `--mem-idle N` idle worker, `--learn`); `/good` `/bad` `/share GROUP` |
| (no `ingest`) | the text store is fed ONLY by `brain.Endless.SyncAtoms(scopes, want)` (`models.SourceAtom`: hash, text, scope, origin, seq, meta; filler/atoms.go, state `atoms.json`); the feeder is the miner: `miner-cli kb memory sync [folder] --global|--principal P --user U --dir D --model M`. The old file loader (`collectDocs`) and `runner memory ingest PATH` were removed 2026-11-01; `modelrunner` imports the miner nowhere (`TestDepguardNoMiner`) |
| `principal` | create / list / show / add-member / remove-member / set-role / set-train / delete / audit, and the stream operations `forget USER`, `export USER --out F` |
| `rollback` | exact crash-safe rollback of a principal (`--to-epoch`, `--to-time`, `--contributor`, `--dry-run`), `history`, `resume` |
| `monitor` | the gates / real-data monitors M1-M6 of a principal's adapter (stored view, `--freeze`, `--freeze-tools`, `--overview FILE`, `--run --enforce`) |
| `learn` | `collect` (usage phase on disk: real tool tasks, verified, outcome + golden log), `cycle` (one learning cycle), `outcome add\|judge\|list` (the outcome log), `adapters list\|activate\|rollback\|show` |
| `eval` | the ONE evaluation frame (`--suite recall\|overview\|tools\|learn\|scale\|spec\|fluency\|all`, `--json FILE`) |
| `stats` | format, per-scope blocks / tokens / runs / disk / resident / write epoch, the principals; `--mem-map N` the structure / orientation map |

Help reference: `../../baseline/w8_help_after.txt` (identical to `w7_help_after.txt`). `Host` abstracts what the files need from the runner command package (`--model/--platform/--offload/--gpu-qos/--verbose`,
the flag parsers, `LLMRunnerOptions`, `ProcStats`).

## The evaluation frame (`core/memory/eval`)

ONE package. `Suite` (suite.go): `Name`, `Doc`, `NeedsModel`, `Thresholds()` (acceptance thresholds as DATA: metric, `>=`/`<=`, bound, `MinN`, source), `Setup` (freezes the data and returns its hash: `Fixture`),
`Run` (metrics with Wilson intervals, tables printed AND returned, per-item rows). The runner (runner.go) judges every metric against the thresholds: `pass`, `fail`, `inconclusive` (fewer than `MinN` items or not
measured: never a pass), `skipped` (needs a model without `--model`, or an input is missing), `error`. `--json` writes the report. Statistics: `gpuer/core/stats` (Wilson, paired proportion, exact sign test) and
`gpuer/core/learn/gate` (learning contrasts); seeds are options.

| suite | measures | thresholds (source) |
|---|---|---|
| `recall` | needle / global / isolation on the frozen corpus (`baseline/endless-corpus.txt`, seed 1, 8 facts, 400 sheets, 20 questions): recall, controls none / full, ttft, probe, footprint | needle >= 7/8, global >= 20/20, isolation 3/3 and 0 leaks |
| `general` | R2 generalisation: the overview questions (size / deps / define / doc-of-title) on a polyglot NON-Go corpus (the sibling projects of the repository: Python, JavaScript/TypeScript, Markdown; `--corpus2`), truth from the file tree and from the declarations and relative imports (harness only) | deps >= .25, size >= .4, doc-of-title >= .35, define >= .4 (half of the main targets) |
| `overview` | R2: define / callers / deps / size / doc-of-title / term-doc at 10/25/50/100 % of the repository files, core-set dilution, map and summary arms; history (generated diary: point / count / aggregate / pattern) | deps >= .5, size >= .8, doc-of-title >= .7, define >= .8, core delta >= -.05, answerable >= .55 |
| `tools` | R3: schema-valid call, right tool, right argument (and the knowledge subset) for brain off / on on >= 200 pooled tasks (3 seeds); paired | valid >= 89/90 and >= off - 1 point, args >= 70/90, knowledge >= 28/40 |
| `noevidence` | W10: questions whose answer is nowhere in the store (fake functions, directories, titles, persons): invented vs "I don't know" answers, the model alone vs the memory arm of the run | memory not above alone + 5 points; <= .5 invented |
| `paraphrase` | W11: multi-fact summaries "in your own words" vs plain: facts stated, tokens/s | asked facts >= .7 |
| `learn` | R3/R5: control arms Full / LearnOff / Seed2 (AdapterOff with an adapter pool: `--adapter-from DIR --adapter-extra-rank N`) on a task set that was not part of the usage phase; `Arms.Evaluate` | gain >= 5 items at p < .05 beyond the seed noise, n >= 100; else no gain / inconclusive |
| `scale` | R1 without a model: ingest tokens/s, disk B/token, cold open in a child process, heap and RSS B/token, open after a crash, crash matrix on `lsm.FaultFS`, kill test | open <= 2 s, RAM <= 1 B/token, ingest >= 3.1k tok/s, disk <= 25 B/token (from 10M tokens), 0 crash / kill failures |
| `spec` | X: brain draft vs plain decoding: acceptance rate, tokens per round, tokens/s with and without the draft index | greedy answers identical (12/12), not slower |
| `fluency` | the main model answers "What is the capital of France?" with Paris in fluent English; a LLaMA-family text smoke test (`--llama`, default the SmolVLM backbone) | AGENTS.md sections 5 and 6 |

`eval --suite all` runs all of them with the defaults (the model suites are skipped without `--model`). The generators of the evaluation data (needle facts, fact sheets, the diary) live in `eval`
with a seed and a hash; the learning loop never reads them.

## Learning from use (`../../baseline/W6-report.md`)

One loop; everything it learns from is REAL: the outcome log of a principal, the principal's own units and its golden log.

- **Outcome log** (`store/outcomes.go`, `models/outcome.go`): an append-only seglog per principal (`<state dir>/outcomes`, global: `<root>/global-outcomes`), one record per event: `recall` (blocks a turn showed, the
  subset the answer used, question as a hash), `tool` (task, normalised call, verified class ok / empty / error / missing-path / test-red, blocks consulted) and `judge` (/good, /bad). Provenance on every record;
  rollback rewrites the log without the records after the cut, of the removed contributor or on removed blocks. The caller writes it (`caller/outcomes.go`: NoteTurn, NoteTool, NoteJudge).
- **Affinity learning** (`store/learn.go`, `worker/affinity.go`): the worker reads the recall records after a watermark (O(new records)), turns them into co-retrieval events and fits the channel combiner
  (`gpuer/core/graph/affinity.Combiner`); the graph is re-scored with the learned weights (state `affinity.bin`). A rollback that removes outcome records undoes it (`ResetLearning`).
- **Learning cycle** (`worker/cycle.go`, `runner memory learn cycle`): training set = rejection-sampled verified tool traces + accepted answers + retrieval-supported next text and cloze on real units (frozen units and
  tasks held out) + replay + self-distillation anchor; the trainer process trains a candidate; the frozen real-data monitors M1 tools, M2 accepted answers, M3 groundedness, M4 cloze, M5 tool-schema validity,
  M6 overview questions measure it. **Promotion only if every guard is shown to hold (non-inferiority) AND at least one task term is significantly better** (`gpuer/core/learn/gate`; otherwise "inconclusive" = keep).
- **Idle worker** (`worker/learnworker.go`): every 10 s of idleness it applies new outcome records; only when the schedule allows it starts the cycle as a separate process (`chat --mem-idle N --learn`).
- **Control arms** (`eval/arms.go`); `Endless.NoLearn` is the "learning off" arm; `chat --learn` (adapter cycles) is off by default.

## Environment variables

None. The memory packages read no environment variable: every knob is an option of its type (`store.Config`, `caller.Config`, `eval.Options`) or a
flag of a measurement program under `internal/cmd`, and the tests run the same way everywhere (fixtures that live outside the module, the tokenizer of
the repo cache or a coder checkout next to modelrunner, are skipped when missing).

## Removed (archived in `../../_quarantine/archived-V2/`)

W1: the KV/device reader (FlintMemory, far-field attention, `--mem-reader=kv`, KV adapter training), statgraph/ctxidx and the lookup/index/state-graph drafters. W2-W5: `core/**`, `filler/{emergent,segment,ingest}` (now `store`),
the V1 directory layout. W6: Hebbian feedback, node consolidation on synthetic data, the synthetic reader adapter, the suite/verdict gate. W7: the per-suite command files, `eval/{accept,diary,evalx}`, `internal/cmd/openbench`.
W8: the retrieval-memory VM ops/kernels (`OP_MEM_*`, `mem_*`, `MemoryAttention`), the k-means / count-trie / graph-spread / `ctx_cell_assign` kernels and ops, `gpuer/index/ivf`, `gpuer/core/quant` PQ/DType/counts,
`internal/synth`, `internal/cmd/tierbench`, the unwired request log (`RequestLog`, `Request*` records), `PromoteExperts`, and the design documents of the removed paths (`docs/DESIGN-*.md`, the old memgraph README).
Reports with the file lists: `../../baseline/W1-report.md` ... `W8-report.md`.
