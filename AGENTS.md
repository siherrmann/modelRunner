# Rules for agents working on modelrunner

These rules apply to every change. Check new and changed code against them before finishing.
They are the project's form of the general Go project rules; where this file is silent, those apply.
The test rules are [TESTING.md](TESTING.md), binding as written there.

## Code

- As simple as possible, simplify before adding. One clean path: no fallbacks, no migration paths,
  no backwards compatibility (not in production yet), no aliases or old names left behind, no feature
  flags, no env switches that change behaviour, no debug leftovers.
- Structure and README follow [queuer](https://github.com/siherrmann/queuer). Go best practices,
  utmost security. Mirror existing patterns.
- Several paths of one functionality (the modalities behind one resource, the checkpoint formats)
  get an interface with one implementation per path.
- Errors wrapped with `%w`, checked with `errors.Is` / `errors.As`; `context.Context` first and
  passed on; every goroutine has an owner and an end; no locks held across a device call.
- Doc comment on every exported and every non obvious unexported identifier, starting with the name.
  Package doc on every package. Comments say why, not what, and are true.

## Go API and CLI

- The root package `modelrunner` is the contract: the `API` interface (`api.go`), implemented by one
  `*ModelRunner` (`var _ API = (*ModelRunner)(nil)`), opened with
  `modelrunner.Open(ctx, modelrunner.Options{...})` and ended with `Close(ctx)`. A model is loaded
  once with `CreateModel` and used by its id; every other call names the model it runs on.
- Names are `<Verb><Resource>`, the resource singular. Per resource the order is Create, Update,
  Delete, Get, List, then its own verbs (Activate, Count, Evaluate, Learn, Bench, Run, Freeze,
  Judge, Export, Resume, Rollback); the same order in the code, the interface, the CLI and the README. A method of a package
  the facade delegates to (`core/modelmanager`, `core/modalities/...`, `core/memory/...`) carries the facade's
  name when it is the same operation: one name for one thing.
- Running a model creates its result: text is a `Completion`, an image an `Image`, recognised
  speech a `Transcription`, synthesised speech a `Speech`, vectors an `Embedding`, scored documents
  a `Ranking`, labels a `Classification`, entities and relations an `Extraction`, sentences a
  `Segmentation`, tabular outputs a `Prediction`. So inference is always `Create<Result>`.
- Create and Update take the model object (`model/`) and return it filled; a batch handed in at
  once is one set object (`CompletionSet`, `EmbeddingSet`, `ExtractionSet`) that comes back with
  the results in the order of its items. Delete, Get and the verbs on one object take the keys
  (`ctx, id ...`). List takes its filter (`<Resource>Filter`, even for one field) and returns a
  slice. Results are model types: no `core/modalities/...` type appears in the API.
- Streaming methods take an `emit` that may be nil and return the final result too. There is no
  second way to stream (no channel, no session) in the API.
- The model objects carry validator tags (`github.com/siherrmann/validator`), one tag per action
  (`cre`, `upd`, `lst` in `model/validate.go`); a method validates its input in its first lines
  with `model.Validate`. No request structs.
- CLI verb-first: `VERB KIND [KEY] [flags]`. Kinds are singular, the key is the one positional
  argument, everything else a flag. The verbs are in `cmd/cli/verbs.go` (ordered); every
  resource is a package `cmd/cli/<resource>/` with `func Resource(c *cli.CLI) []cli.Command`;
  `cmd/cli/commands` assembles them for `cmd/runner`. The one direct verb is the workflow
  `chat` (the interactive conversation); one learning cycle of a principal is `create checkpoint`. Every
  command prints with `-o table|json|id` (`id`: only the keys). The help is grouped by verb (cobra
  groups), sorting off.
- A command that runs a model takes the checkpoint with `--model PATH`: the CLI creates the model,
  runs the call and deletes the model again. One process, one model; a host that keeps models
  loaded uses the Go API.

## Layout

modelrunner is a library and a command line, module `github.com/siherrmann/modelrunner`.
[coder](../coder) imports the root package `modelrunner`, `model`, `core/modelmanager`, the
modality packages and parts of `core/` (`templates`, `media`, `knowledge`), so an import path is
part of the contract: moving a package changes coder too. It builds on [gpuer](../gpuer) and never
imports coder or miner.

The top level stays small, as in [miner](../miner): the facade, its types, the command line, `core/`,
examples and tests. Everything behind the facade lives in `core/`, one concern per package;
where one functionality has several paths behind an interface, each path is a package of its own
under one folder (`core/modalities/<modality>`, `core/formats/<format>`).

- root package `modelrunner`: the `API` interface and the `*ModelRunner` facade,
  `modelrunner<Resource>.go` per resource (`modelrunnerModel.go`, `modelrunnerCompletion.go`, ...),
  each with its test file. `mocks/`: the mock of the `API`.
- `model/`: the model objects and filters of the API with their validator tags (`validate.go`), and
  the model specs and training types the engines share.
- `cmd/runner/`: the main, thin: it calls `cli.Execute` with `commands.All`.
- `cmd/cli/`: the core of the command line, which talks to models only through the facade and
  `model/`: `verbs.go` (the ordered verbs and their help groups), `cli.go` (`CLI`: the global flags
  and the `*modelrunner.ModelRunner` of one run, opened once and closed at the end; `Command`;
  `Print` with `-o`), `root.go` (the cobra tree built from the commands, `Execute`). One package per
  resource and `cmd/cli/commands`, which assembles them. What two or more resources share lives in
  the core.
- `cmd/inspect_gguf/`: a developer tool that prints a GGUF file's metadata.
- `core/`: the machinery behind the facade. The package `core` itself: the device context, the
  weight loading and the `Runner` contract. Below it, one concern per package:
  - `modelmanager`: the catalogue of several language models of a host, of which only the active
    one is loaded (load at the VRAM floor, promotion, parked KV); its methods carry the facade's
    names.
  - `modalities/<modality>`: one engine per modality (`llm`, `vlm`, `diffusion`, `audio`, `tts`,
    `embed`, `rerank`, `extract`, `segment`, `encoder`, `tabular`), the loading and forward pass
    of its checkpoints. The facade reaches them only through the interface of its resource.
  - `formats/<format>`: the checkpoint formats (`gguf`, `safetensors`, `onnx`, `pytorch`,
    `mmproj`) and the format-agnostic `resolver`.
  - `graph` (graph blocks, KV layout, shared GPU ops), `media` (tokenizers, samplers, image and
    audio codecs), `templates` (chat templates), `pipeline` (the decode session), `training` (the
    training engine).
  - `memory`: the endless memory (`brain`, `store`, `worker`, `eval`, ...); `knowledge`: what the
    knowledge workspace of a host needs from a model (embedder, entities, head sync).
- `example/`: compiled by CI, the shortest working library programs.
- `docs/`: what is too long for the README; `docs/architecture.md` is the way of a call through the packages.
- `tests/`: the black-box suites on real hardware and real checkpoints (see TESTING.md).
- No `helper`, `util`, `common` package: a function lives next to its callers.

## Tests

[TESTING.md](TESTING.md) is binding. In short: one `<source>_test.go` per source file, one test
function per function and method, every case a `t.Run` subtest, testify only, unit tests hermetic
(no model files, no GPU, no network): the facade is tested through fakes of the interface of each
resource, the engines through `mocks` and the CPU platform. Real hardware and checkpoints belong in
`tests/`. Every CLI resource package is tested through the real root on a fake API, every output
mode.

## Before finishing

Run these by hand:

```bash
gofmt -l .                                   # prints nothing
go vet ./...
GOOS=linux go vet ./...
GOOS=windows go vet ./...
make lint                                    # golangci-lint with .golangci.yml
make vuln                                    # after a change of go.mod
go test -count=1 -timeout 600s ./...
```
