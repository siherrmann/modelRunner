# modelrunner

[![Go Reference](https://pkg.go.dev/badge/github.com/siherrmann/modelrunner.svg)](https://pkg.go.dev/github.com/siherrmann/modelrunner)
[![Go Coverage](https://github.com/siherrmann/modelrunner/wiki/coverage.svg)](https://raw.githack.com/wiki/siherrmann/modelrunner/coverage.html)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/siherrmann/modelrunner/blob/main/LICENSE)
[![Lint](https://img.shields.io/github/actions/workflow/status/siherrmann/modelrunner/lint.yml?branch=main&label=Lint)](https://github.com/siherrmann/modelrunner/actions/workflows/lint.yml)
[![CodeQL](https://img.shields.io/github/actions/workflow/status/siherrmann/modelrunner/codeql.yml?branch=main&label=CodeQL)](https://github.com/siherrmann/modelrunner/actions/workflows/codeql.yml)
[![Gosec](https://img.shields.io/github/actions/workflow/status/siherrmann/modelrunner/gosec.yml?branch=main&label=Gosec)](https://github.com/siherrmann/modelrunner/actions/workflows/gosec.yml)
[![Security Policy](https://img.shields.io/badge/Security-Policy-blue.svg)](SECURITY.md)
[![Dependabot](https://img.shields.io/badge/Dependabot-enabled-blue.svg?logo=dependabot)](.github/dependabot.yml)

<p align="center"><img src=".github/assets/modelRunner.svg" alt="modelRunner" width="320"></p>

Run AI models locally on the GPU of the machine, in pure Go, on the [`gpuer`](https://github.com/siherrmann/gpuer) compute engine.

## 💡 Goal of this package

modelrunner loads models and runs them on Metal, CUDA, ROCm or the CPU: language and vision-language
models, image diffusion, speech recognition and synthesis, embeddings, rankings, entity and relation
extraction, sentence segmentation and tabular models. It trains low-rank adapters and tabular models,
and keeps an endless memory per user and group.

It is built for machines whose device memory is smaller than the model: the layers that do not fit
stream from host RAM or straight from the disk (`mmap`), the KV cache is quantized by default, and a
persistent KV chunk store lets a later run reuse the prefill of a shared prompt prefix.

There is one way in: the `API` interface, implemented by `*ModelRunner`. A model is loaded once with
`CreateModel` and named by its id; running it creates its result (`CreateCompletion`, `CreateImage`,
...). The command line is the same API, verb first.

---

## 🛠️ Installation

```shell
go get github.com/siherrmann/modelrunner
```

The command line, without Cgo:

```shell
CGO_ENABLED=0 go build -o runner ./cmd/runner
```

---

## 🚀 Getting started

[`example/t2t/main.go`](example/t2t/main.go) is the shortest working program; CI builds it, so it
cannot drift from the API:

```go
ctx := context.Background()

mr, err := modelrunner.Open(ctx, modelrunner.Options{})
if err != nil {
	log.Fatalf("open: %v", err)
}
defer mr.Close(ctx)

m, err := mr.CreateModel(ctx, &model.Model{Kind: model.KIND_COMPLETION, Path: modelPath})
if err != nil {
	log.Fatalf("create model: %v", err)
}

c, err := mr.CreateCompletion(ctx, &model.CompletionSet{
	Model:     m.ID,
	Items:     []model.Completion{{Prompt: prompt}},
	MaxTokens: 64,
}, nil)
if err != nil {
	log.Fatalf("create completion: %v", err)
}
fmt.Println(c.Items[0].Text)
```

```shell
go run ./example/t2t path/to/model.gguf "What is the capital of France?"
```

The same from the command line:

```shell
runner create completion --model path/to/model.gguf --prompt "What is the capital of France?"
```

---

## Go package

Every method validates its input first (the validator tags of the `model` objects) and fails with an
error that wraps `model.ErrInvalid`, `model.ErrNotFound`, `model.ErrExists` or `model.ErrKind` (a
model of another kind than the call needs), so callers check with `errors.Is`. Per resource the
methods come in the order Create, Update, Delete, Get, List, then the resource's own verbs. A method
that streams takes an `emit` that may be nil and returns the final result as well.

### Open and Close

`Open(ctx, Options)` loads nothing. `Options` belong to the device, not to a model:

| Field | Meaning | Zero value |
| :--- | :--- | :--- |
| `Platform` | `gpuer.PLATFORM_AUTO`, `_CPU`, `_METAL`, `_CUDA`, `_ROCM` | auto: the best there is |
| `Offload` | where the weights that do not fit live: `core.OFFLOAD_RAM` or `core.OFFLOAD_DISK` | RAM |
| `QoS` | priority of the device work (`backend.QO_S_BACKGROUND` keeps the desktop responsive) | background |
| `GPULimitMB` | the most device memory the models may take; the layers beyond it stream | all there is |
| `KVOffload` | where the KV cache lives: `core.KV_OFFLOAD_NONE`, `core.KV_OFFLOAD_RAM` (host memory the device works on in place) or `core.KV_OFFLOAD_DISK` (a memory-mapped file, so the context is bounded by the disk) | device memory |
| `ChunkStoreDir`, `ChunkStoreMaxBytes`, `ChunkStoreHostBytes`, `ChunkStoreDirect` | the persistent KV chunk store, its bound on disk, its host-RAM tier, unbuffered reads | off |
| `MemoryDir` | the folder of the endless memory | no memory |
| `Verbose` | progress of the loaders and trainers on stderr | quiet |

`Close(ctx)` waits for the running calls, unloads every model and closes the memory.

### Model

```go
CreateModel(ctx, *model.Model) (*model.Model, error)
UpdateModel(ctx, *model.Model) (*model.Model, error)
DeleteModel(ctx, id string) error
GetModel(ctx, id string) (*model.Model, error)
ListModel(ctx, model.ModelFilter) ([]model.Model, error)
CountToken(ctx, id, text string) (int, error)
```

`CreateModel` loads the checkpoint at `Path` as a model of `Kind` (`KIND_COMPLETION`, `KIND_IMAGE`,
`KIND_TRANSCRIPTION`, `KIND_SPEECH`, `KIND_EMBEDDING`, `KIND_RANKING`, `KIND_EXTRACTION`,
`KIND_SEGMENTATION`, `KIND_PREDICTION`, `KIND_ADAPTER`) and keeps it under `ID` (default: the base
name of the path). What belongs to one model is a field of it: `Projector` (the image or audio
tower of a language model; empty: the towers that lie next to it, see [Images and audio](#images-and-audio)),
`DraftHead` (the multi-token-prediction head; empty: the file `mtp-<model file>` next to the model,
`model.DRAFT_HEAD_NONE`: none), `KVOffload` (overrides the option of the runner for this model),
`RelationPath` (a GLiREL checkpoint), `ControlNet`, `Adapter` and
`AdapterScale`, `WeightQuant` (the format of all weights, see [Weight formats](#weight-formats)), `KVQuant`,
`PinnedRatio`, `ContextLength`, `KVBudgetBytes`, `MaxBatch`, the `LoRA*` branch and `BlockSize` and
`BlockSteps` of a block-diffusion checkpoint, which does not store them. `UpdateModel`
swaps the adapter without a reload. `Get` and `List` fill the status (`Architecture`, `Active`,
`Loading`, `Err`). `DeleteModel` waits for the calls running on the model.

#### Weight formats

Every weight keeps the format it is stored in, whatever the architecture. `WeightQuant` (`--weight-quant`, `-w`)
names a smaller one, `q8_0`, `q6_k`, `q4_1` or `q4_k`: every matrix of the model that gets smaller by it is converted on
load, the routed experts, the token embedding and the output layer included, from any stored format. Nothing ever gets
larger, and norms and other small tables stay as they are. Smaller weights are read faster, and more experts fit into
the memory of the device; the price is accuracy. By default the experts of a model that does not fit into memory move to
smaller formats as far as necessary; `native` forbids that too.

| Decode tok/s, ROCm, prompt of about 400 tokens | as stored | `q8_0` | `q6_k` | `q4_1` | `q4_k` |
| --- | --- | --- | --- | --- | --- |
| Inkling 2 Mini (Q8_0) | 27.2 | as stored | 30.4 | 45.7 | 43.4 |
| Qwen4 35B-A3B (FP8) | 37.7 | 38.7 | TODO | 63.9 | 63.7 |

#### Mistral 5 Nano

The GGUF architecture `nemochonk` (`NemoChonk-Nano-95B-A7B-Preview`, 95B parameters, 6.7B active per
token) mixes gated delta product layers with sparse attention layers and carries three residual
streams. Its experts run in the stored MXFP4 format. Two more files of the same repository are used
when they lie next to the model: `mmproj-*.gguf` lets it read images, and `mtp-*.gguf` drafts up to
three tokens which the model then checks in one pass, so the answer stays the same.

[`core/modelmanager`](core/modelmanager) is the catalogue a host keeps of several language models with one
active at a time: `ListModel`, `GetModel` and `ActivateModel`, which parks the KV cache of the
previous model in host RAM and promotes the next one from its minimal floor in the background.

### Completion

```go
CreateCompletion(ctx, *model.CompletionSet, emit func(model.Token)) (*model.CompletionSet, error)
```

The items of a set run as one batch; each comes back with its `Text`, the set with its `Stats`
(prompt, cached and output tokens, prefill and decode time). `System`, `MaxTokens` and `Sampling`
apply to every item that sets none; an item brings its `History`, its `Images` and `Audio` (for a
model with such a tower) and its own budget and sampling; the messages of a history may carry images
and audio too. The text of a Qwen or Mistral model that thinks starts with its reasoning between `<think>` and
`</think>`. `Speculative` picks the decode strategies
(`auto`, `brain`, `jacobi`, `off`). With `User` set the completion reads and extends that user's
endless memory. Grammar-constrained generation stays in `core/modalities/llm` (`llm.Command`).

#### Images and audio

A language model sees or hears when a tower for it is found: tensors inside its own checkpoint, a file
`mmproj*.gguf` or a checkpoint folder of the same model next to it, or the checkpoint named by `Projector` (a GGUF, a
safetensors file or a checkpoint folder). The marks in the prompt come from the tower, so every family
works alike:

| Language model | Tower |
| :--- | :--- |
| Gemma 4 | SigLIP or the unified patch embedder for images, the conformer for audio |
| SmolVLM | SigLIP with the pixel-shuffle connector |
| Qwen2.5-VL, olmOCR 2 | the window-attention vision transformer |
| Qwen 4 | the Qwen3-VL vision transformer; it comes from the Hugging Face checkpoint, a GGUF of the text model borrows it with `Projector` |
| Mistral 5 Nano | the Pixtral vision transformer |

### Image, Transcription, Speech and Voice

```go
CreateImage(ctx, *model.Image, emit func(model.ImageStep)) (*model.Image, error)
CreateTranscription(ctx, *model.Transcription, emit func(model.Token)) (*model.Transcription, error)
CreateSpeech(ctx, *model.Speech, emit func(model.AudioChunk)) (*model.Speech, error)
ListVoice(ctx, model.VoiceFilter) ([]model.Voice, error)
```

An image comes from Stable Diffusion 1.5 (with ControlNet and adapters), SDXL or FLUX, as PNG bytes;
`emit` hears every denoising step. A transcription is the text of an audio file. Speech is mono PCM
at its `SampleRate`, streamed chunk by chunk.

### Embedding, Ranking, Classification, Extraction and Segmentation

```go
CreateEmbedding(ctx, *model.EmbeddingSet) (*model.EmbeddingSet, error)
CreateRanking(ctx, *model.Ranking) (*model.Ranking, error)
CreateClassification(ctx, *model.Classification) (*model.Classification, error)
CreateExtraction(ctx, *model.ExtractionSet) (*model.ExtractionSet, error)
CreateSegmentation(ctx, *model.Segmentation) (*model.Segmentation, error)
```

Embeddings take texts, images and audio (with `Dim` cutting a Matryoshka vector short). A ranking
scores documents against a query, best first; a classification runs the head of a ranking model on
one text. An extraction finds the entities of the given labels and, with `Relations`, the relations
between them (from GLiREL when the model has a `RelationPath`, otherwise from GLiNER's relation
prompting), with byte offsets into the text. A segmentation splits a text into sentences.

### Adapter, Choice, Predictor and Prediction

```go
CreatePrediction(ctx, *model.Prediction) (*model.Prediction, error)
CreateChoice(ctx, *model.ChoiceSet) (*model.ChoiceSet, error)
CreateAdapter(ctx, *model.Adapter) (*model.Adapter, error)
GetAdapter(ctx, path string) (*model.Adapter, error)
EvaluateAdapter(ctx, *model.Adapter) (*model.Adapter, error)
LearnAdapter(ctx, modelID string, fresh, replay, holdout []model.TrainExample, model.LearnOptions) (model.LearnReport, error)
BenchAdapter(ctx, modelID string, model.BenchOptions) (model.BenchResult, error)
CreatePredictor(ctx, *model.Predictor) (*model.Predictor, error)
GetPredictor(ctx, path string) (*model.Predictor, error)
EvaluatePredictor(ctx, modelID string, model.TabularDataset) (float64, error)
```

An adapter model (`KIND_ADAPTER`) trains a low-rank adapter on a JSONL dataset and writes it to
`Path`; `EvaluateAdapter` scores a dataset with the base model and with the adapter, `LearnAdapter`
is one gated online update with replay and holdout, `BenchAdapter` measures the training throughput.
`CreateChoice` scores fixed options as the continuation of prompts. A predictor is a tabular MLP
trained from a spec and datasets; a prediction model (`KIND_PREDICTION`) runs it on feature rows.

### The endless memory

With `Options.MemoryDir` set, every user has one endless conversation and every group a shared
store. The memory resources:

| Resource | Methods |
| :--- | :--- |
| Principal (a person or a group) | `CreatePrincipal`, `DeletePrincipal`, `GetPrincipal`, `ListPrincipal`, `ExportPrincipal` |
| Member of a group | `CreateMember`, `UpdateMember`, `DeleteMember`, `ListMember` |
| Conversation of a user | `DeleteConversation` |
| Audit log | `ListAudit` |
| Rollback (exact, crash-safe) | `CreateRollback`, `ListRollback`, `ResumeRollback` |
| Outcome (verified tool results) | `CreateOutcome`, `ListOutcome`, `JudgeOutcome` |
| Checkpoint (an adapter version of a principal) | `CreateCheckpoint` (one gated learning cycle), `GetCheckpoint`, `ListCheckpoint`, `ActivateCheckpoint`, `RollbackCheckpoint` |
| Monitor of a principal's adapter | `GetMonitor`, `RunMonitor`, `FreezeMonitor` |
| Stat of the memory | `GetStat` |
| Memory evaluation | `EvaluateMemory` |

A call that needs a language model (a checkpoint, a monitor run, an evaluation) names a loaded model
by its id.

### Context length and the KV cache

The context of one sequence is the smallest of an explicit `ContextLength`, the checkpoint's own
context length, and the largest power of two whose KV cache fits the budget (`KVBudgetBytes`, else
derived from the device). The chosen value and the reason are printed at load; an explicit request
the checkpoint or the budget cannot meet is an error, never a silent clamp.

Gemma-4 E4B reports a 131,072-token context, but one sequence's fp32 KV cache is ~1.3 GB at 4096
tokens. So the KV cache is **quantized by default** (`q8_0`): the same budget holds about 3.5x the
context. It is close to lossless, not exact: most models answer byte for byte as with `fp32`, Qwen3
0.6B words its answer differently after about 100 characters. `KVQuant` picks the format:

```
q8_0    (default)  ~0.28x the fp32 footprint, near-lossless
q4_0  or q4_1      ~0.19x, lossy 4-bit
fp32               the full-precision cache
```

Only backends that ship the quantized-KV kernels use it; on any other backend the fp32 cache is
used and a note is printed.

`MaxBatch` splits the KV pool into regions, each remembering the tokens it holds: a prompt that
extends an earlier one only prefills the new tokens (`Stats.CachedTokens`). When the device memory
limit (`GPULimitMB`) and the pinned ratio (`PinnedRatio`) disagree, the limit wins.

---

# 🖥️ CLI

## Installation

```shell
go install github.com/siherrmann/modelrunner/cmd/runner@latest
```

## Usage

```
runner VERB KIND [KEY] [flags]
runner chat [flags]
```

Every command is a verb, the kind of resource and at most one key; everything else is a flag. A
command that runs a model takes the checkpoint with `--model PATH`: the CLI loads it for the run and
unloads it again (a host that keeps models loaded uses the Go API). Every command prints with
`-o table` (default), `-o json` or `-o id` (only the keys, one per line). The help is grouped by
verb: `runner --help`, `runner create --help`, `runner create completion --help`.

## Available commands

| Verb | Kinds |
| :--- | :--- |
| `create` | `completion`, `image`, `transcription`, `speech`, `embedding`, `ranking`, `classification`, `extraction`, `segmentation`, `prediction`, `predictor`, `adapter`, `choice`, `principal`, `member`, `rollback`, `outcome`, `checkpoint` |
| `update` | `member` |
| `delete` | `principal`, `member`, `conversation` |
| `get` | `model`, `predictor`, `adapter`, `principal`, `checkpoint`, `monitor`, `stat` |
| `list` | `voice`, `principal`, `member`, `audit`, `rollback`, `outcome`, `checkpoint` |
| `activate` | `checkpoint` |
| `count` | `token` |
| `evaluate` | `predictor`, `adapter`, `memory` |
| `learn` | `adapter` |
| `bench` | `completion`, `adapter` |
| `run` | `monitor` |
| `freeze` | `monitor` |
| `judge` | `outcome` |
| `export` | `principal` |
| `resume` | `rollback` |
| `rollback` | `checkpoint` |
| `chat` | the interactive conversation, one turn per line |

## Global flags

| Flag | Meaning | Default |
| :--- | :--- | :--- |
| `-p, --platform` | `auto`, `cpu`, `metal`, `cuda`, `rocm` | `auto` |
| `--offload` | where the weights that do not fit live: `ram`, or `disk` for a scratch file the system pages in | `ram` |
| `--gpu-qos` | `background`, `default`, `high` (`high` only on a headless machine) | `background` |
| `--gpu-limit-mb` | most device memory the models may take | all |
| `--kv-offload` | `memory`, `ram` (host memory the device works on in place: more room for weights and context, slower) or `disk` (a scratch file the system pages in) | `memory` |
| `--chunk-store`, `--chunk-store-max-gb`, `--chunk-store-host-mb`, `--chunk-store-direct` | the persistent KV chunk store | off |
| `--memory-dir` | the folder of the endless memory | none |
| `-v, --verbose` | progress on stderr | off |
| `-o, --output` | `table`, `json`, `id` | `table` |

## Examples

```shell
# Text, streamed; a batch of prompts; a vision-language model
runner create completion -m gemma.gguf -t "Explain the KV cache in one sentence."
runner create completion -m gemma.gguf -t "Hello" -t "Bonjour" -n 32 -o json
runner create completion -m gemma.gguf --image photo.jpg -t "What is in the picture?"   # mmproj*.gguf lies next to the model
runner create completion -m qwen4.gguf --projector ./Qwen4-checkpoint --image a.png --image b.png -t "Compare them."

# A chat; /image PATH and /audio PATH attach a file to the next turn
runner chat -m gemma.gguf

# Chat, with the endless memory of a user
runner chat -m gemma.gguf --memory-dir ./mem --user alice

# Images, speech, transcription
runner create image -m ./sd15 --prompt "a lighthouse at dusk" --steps 20 --out lighthouse.png
runner create speech -m ./kokoro --text "Hello there." --voice af_heart --out hello.wav
runner create transcription -m ./whisper --audio hello.wav

# Embeddings, rankings, extraction, segmentation
runner create embedding -m ./embeddinggemma -t "first text" -t "second text" -o json
runner create ranking -m ./reranker --query "gpu memory" -d "VRAM is scarce" -d "Bread recipes"
runner create extraction -m ./gliner -t "Ada Lovelace worked with Charles Babbage." -l person --relation "worked with"
runner create segmentation -m ./sat --stdin < article.txt

# Training
runner create adapter -m model.gguf --data train.jsonl --eval eval.jsonl --out style.safetensors
runner evaluate adapter style.safetensors -m model.gguf --data eval.jsonl

# The endless memory: the first chat with a user creates it (with the tokenizer of the model)
runner --memory-dir ./mem chat -m gemma.gguf --user alice
runner --memory-dir ./mem create principal team --admin alice
runner --memory-dir ./mem create member bob --principal team --role reader
runner --memory-dir ./mem list principal
runner --memory-dir ./mem create checkpoint team --model gemma.gguf
runner --memory-dir ./mem list checkpoint --principal team
```

---

# 🧩 Supported models

What loads today, by kind. A model whose checkpoint is listed here was run on real hardware;
the others are covered by the tests named in [`tests/`](tests). Decode is the fastest mean decode
rate measured on each platform of [Settings](#-settings) (Apple M2 Pro, RX 9070 XT, Ryzen 9 9950X)
with `runner bench completion --batches 1 -n 64`, in tokens per second.

| Kind | Checkpoints | Formats | Decode (tok/s): Metal / ROCm / CPU |
| :--- | :--- | :--- | :--- |
| Completion | `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it` | GGUF, safetensors (`q4_k` on load) | E2B: TODO / 126.1 / 18.7<br>E4B: 35.0 / 94.0 / 10.8 |
| Completion | `HuggingFaceTB/SmolLM2-360M-Instruct`, `Qwen/Qwen3-0.6B` | GGUF, safetensors | SmolLM2: TODO / 250.2 / 61.1<br>Qwen3: TODO / 269.6 / 47.3 |
| Completion | `Qwen/Qwen3.8-27B`, `prism-ml/Ternary-Bonsai-2-27B-gguf` | GGUF | Qwen3.8: TODO / 4.8 / 2.3<br>Bonsai: TODO / 53.4 / 2.7 |
| Completion | `thinkingmachines/Inkling-2-Mini` | GGUF | TODO / 27.2 / TODO; with `-w q4_1`: TODO / 45.7 / TODO |
| Completion + image | `NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano) | GGUF (MXFP4) | TODO / 18.3 / TODO |
| Completion | `Qwen/Qwen4-35B-A3B-FP8`, `TernaryNet/T-Qwen4-35B-A3B-GGUF` | safetensors (FP8; the experts stay in it), GGUF (two-file split) | Qwen4 FP8: TODO / 37.7 / TODO, with `-w q4_k`: TODO / 63.7 / TODO<br>T-Qwen4: TODO / 49.1 / 4.9 |
| Completion | `dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1` | safetensors (`BlockSize`, `BlockSteps`) | TODO / 42.2 / 20.5 (8 passes per block of 32) |
| Completion + image | `HuggingFaceTB/SmolVLM-256M-Instruct` | GGUF | TODO / 328.2 / 123.0 |
| Completion + image | `allenai/olmOCR-2-7B-1025` | GGUF, safetensors | TODO / 93.1 / 7.9 |
| Completion + image | `google/gemma-4-E4B-it` | GGUF, safetensors | 35.0 / 94.0 / 10.8 |
| Image | `stable-diffusion-v1-5/stable-diffusion-v1-5`, `segmind/tiny-sd` | GGUF, safetensors, diffusers | |
| Transcription | `nvidia/parakeet-ctc-0.6b`, `nvidia/nemotron-3.5-asr-streaming-0.6b` | GGUF | |
| Speech | `kyutai/pocket-tts` | safetensors | |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` | safetensors | |
| Ranking, classification | `cross-encoder/ms-marco-MiniLM-L6-v2` | safetensors | |
| Extraction | `urchade/gliner_small-v2.1`, `jackboyla/glirel_beta` | safetensors | |
| Segmentation | `segment-any-text/sat-3l-sm` | safetensors | |
| Prediction | – | modelrunner's own | |

---

# 📊 Settings

What every load setting costs and buys on each platform, measured with Gemma 4 E4B
(`gemma-4-E4B-it-Q4_K_M.gguf`; 42 layers, 2.3 GB of layer weights beside the per-layer embeddings)
through `runner bench completion --batches 1 -n 64`. Prefill is the 361-token prompt, decode the
mean of the 39-, 109- and 361-token prompts. Every row ran twice, the second time in reverse order;
the numbers are the mean. "On the device" is what the loader kept in device memory under the limit;
the rest streams.

## Metal

Apple M2 Pro, 32 GB unified memory. This machine slows down as it heats up, which is why the order
was reversed. Memory is the peak footprint of the process, which on unified memory includes what
the device holds. The pinned rows were measured for decode only.

| Setting | Flags | On the device | Prefill (tok/s) | Decode (tok/s) | Memory |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Fully resident | (default) | 42 / 42 layers | 295 | 34.7 | 7.0 GB |
| KV cache fp32 | `-k fp32` | 42 / 42 layers | 301 | 35.0 | 7.5 GB |
| KV cache 4 bit | `-k q4_0` / `-k q4_1` | 42 / 42 layers | 290 | 33.6 | 7.4 GB |
| KV cache in a file | `--kv-offload disk` | 42 / 42 layers | 295 | 34.4 | 5.7 GB |
| Weights streamed from RAM | `--gpu-limit-mb 2048` | 35 / 42 layers | 284 | 32.2 | 6.5 GB |
| | `--gpu-limit-mb 1536` | 25 / 42 layers | 295 | 32.1 | 6.9 GB |
| | `--gpu-limit-mb 1024` | 16 / 42 layers | 294 | 32.2 | 7.4 GB |
| Weights streamed from the SSD | `--gpu-limit-mb 2048 --offload disk` | 35 / 42 layers | 295 | 32.4 | 5.8 GB |
| | `--gpu-limit-mb 1536 --offload disk` | 25 / 42 layers | 295 | 32.3 | 5.2 GB |
| Streamed, KV cache in a file | `--gpu-limit-mb 1024 --offload disk --kv-offload disk` | 16 / 42 layers | 290 | 32.1 | 4.2 GB |
| Half the FFN rows pinned | `--gpu-limit-mb 1536 --pinned-ratio 0.5` | 9 layers + 896 MB of rows | – | 31.9 | 8.7 GB |
| All FFN rows pinned | `--gpu-limit-mb 1536 --pinned-ratio 1` | 1 layer + 1350 MB of rows | – | 31.4 | 9.8 GB |
| From the SSD, half pinned | `--gpu-limit-mb 1536 --offload disk --pinned-ratio 0.5` | 9 layers + 896 MB of rows | – | 32.2 | 5.1 GB |

- **Streaming costs about 7 % of decode and almost no prefill.** On unified memory a streamed
  layer is not copied over a bus, so 26 streamed layers cost no more than 7.
- **`--offload disk` is the setting that saves memory.** The streamed layers live in a scratch
  file the system pages in, which saves up to 1.7 GB against `ram` at the same speed.
- **The KV cache format changes neither speed nor much memory at this context.** `q8_0` is the
  default. The 4-bit formats pay off at long contexts, where the cache outgrows the weights: they
  hold 1.5x the context of `q8_0` in the same memory, cost about 3 % of speed for the rotation
  described under [Every setting on every model](#every-setting-on-every-model), and change the
  wording, not the content, of an answer. `--kv-offload disk` moves the cache into a file at no
  cost in speed and saves 1.3 GB.
- **Pinned rows do not pay on a Mac.** They take the place of resident layers and cost memory,
  while streaming a layer is nearly free: half the rows pinned decode as fast as none and take
  1.7 GB more.
- **The persistent KV chunk store** (`--chunk-store DIR`) reuses whole chunks of 256 tokens: the
  second run of an 873-token prompt took 768 tokens from the store and prefilled in 0.58 s
  instead of 3.1 s.

> [!TIP]
> **Highest performance:** fully resident with the default flags: 295 tok/s prefill, 34.7 tok/s
> decode, 7.0 GB.<br>
> **Best compromise:** `--kv-offload disk`: 295 tok/s prefill, 34.4 tok/s decode, 5.7 GB.<br>
> **Lowest hardware:** `--gpu-limit-mb 1024 --offload disk --kv-offload disk`: 290 tok/s prefill,
> 32.1 tok/s decode, 4.2 GB.

## ROCm

AMD Radeon RX 9070 XT (16 GB, gfx1201) on PCIe, AMD Ryzen 9 9950X, 64 GB RAM, Windows 11. Memory
is the peak resident memory of the process in host RAM; device memory is separate here.

| Setting | Flags | On the device | Prefill (tok/s) | Decode (tok/s) | Host RAM |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Fully resident | (default) | 42 / 42 layers | 2699 | 94.0 | 1.7 GB |
| KV cache fp32 | `-k fp32` | 42 / 42 layers | 2516 | 93.1 | 2.2 GB |
| KV cache 4 bit | `-k q4_0` / `-k q4_1` | 42 / 42 layers | 2604 | 92.0 | 2.0 GB |
| KV cache in a file | `--kv-offload disk` | 42 / 42 layers | 1615 | 81.6 | 2.8 GB |
| Weights streamed from RAM | `--gpu-limit-mb 2048` | 35 / 42 layers | 1802 | 74.0 | 3.8 GB |
| | `--gpu-limit-mb 1536` | 25 / 42 layers | 1613 | 74.2 | 5.0 GB |
| | `--gpu-limit-mb 1024` | 16 / 42 layers | 1492 | 76.4 | 5.7 GB |
| Weights streamed from the SSD | `--gpu-limit-mb 2048 --offload disk` | 35 / 42 layers | 1480 | 68.8 | 4.4 GB |
| | `--gpu-limit-mb 1536 --offload disk` | 25 / 42 layers | 1388 | 71.1 | 5.3 GB |
| Streamed, KV cache in a file | `--gpu-limit-mb 1024 --offload disk --kv-offload disk` | 16 / 42 layers | 1158 | 67.9 | 7.9 GB |
| Half the FFN rows pinned | `--gpu-limit-mb 1536 --pinned-ratio 0.5` | 9 layers + 896 MB of rows | 1416 | 74.7 | 6.8 GB |
| All FFN rows pinned | `--gpu-limit-mb 1536 --pinned-ratio 1` | 1 layer + 1350 MB of rows | 1280 | 74.0 | 8.1 GB |
| From the SSD, half pinned | `--gpu-limit-mb 1536 --offload disk --pinned-ratio 0.5` | 9 layers + 896 MB of rows | 1186 | 69.7 | 6.9 GB |

- **Streaming costs about a fifth of decode and a third to more than half of prefill.**
  A streamed layer crosses PCIe on every step, unlike on unified memory. How many layers stream matters little:
  7 and 26 streamed layers decode at the same speed.
- **`--offload disk` saves no host RAM here**: the resident memory of the process grows instead,
  and decode drops by another 4 to 7 %.
- **The KV cache format changes speed by at most 2 %.** As on the Mac, the 4-bit formats are for
  long contexts.
- **Pinned rows do not pay here either.** Decode stays at 74 tok/s with none, half or all of the
  rows pinned, while prefill drops and host RAM grows by up to 3 GB.
- **`--kv-offload disk` costs about 13 % of decode here and saves no host RAM.** The file is
  registered with the GPU, which keeps it in host RAM, and every KV read and write crosses PCIe.

> [!TIP]
> **Highest performance:** fully resident with the default flags: 2699 tok/s prefill, 94.0 tok/s
> decode, 1.7 GB host RAM.<br>
> **Best compromise:** `--gpu-limit-mb 2048`: 2 GB of device memory, 1802 tok/s prefill,
> 74.0 tok/s decode, 3.8 GB host RAM.<br>
> **Lowest hardware:** `--gpu-limit-mb 1024`: 1 GB of device memory, 1492 tok/s prefill,
> 76.4 tok/s decode, 5.7 GB host RAM.

## CPU

The same AMD Ryzen 9 9950X (16 cores), 64 GB RAM, Windows 11, with `-p cpu`. Memory is the peak
resident memory of the process.

| Setting | Flags | On the device | Prefill (tok/s) | Decode (tok/s) | Memory |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Fully resident | (default) | 42 / 42 layers | 86 | 9.9 | 13.4 GB |
| KV cache fp32 | `-k fp32` | 42 / 42 layers | 91 | 10.8 | 13.3 GB |
| KV cache 4 bit | `-k q4_0` / `-k q4_1` | 42 / 42 layers | 79 | 9.9 | 13.0 GB |
| KV cache in a file | `--kv-offload disk` | 42 / 42 layers | 88 | 9.6 | 12.4 GB |
| Weights streamed from RAM | `--gpu-limit-mb 2048` | 35 / 42 layers | 86 | 8.0 | 13.9 GB |
| | `--gpu-limit-mb 1536` | 25 / 42 layers | 85 | 6.6 | 14.7 GB |
| | `--gpu-limit-mb 1024` | 16 / 42 layers | 77 | 5.7 | 14.8 GB |
| Weights streamed from the SSD | `--gpu-limit-mb 2048 --offload disk` | 35 / 42 layers | 84 | 7.3 | 14.6 GB |
| | `--gpu-limit-mb 1536 --offload disk` | 25 / 42 layers | 81 | 5.5 | 14.6 GB |
| Streamed, KV cache in a file | `--gpu-limit-mb 1024 --offload disk --kv-offload disk` | 16 / 42 layers | 84 | 4.5 | 15.9 GB |
| Half the FFN rows pinned | `--gpu-limit-mb 1536 --pinned-ratio 0.5` | 9 layers + 896 MB of rows | 86 | 4.9 | 16.7 GB |
| All FFN rows pinned | `--gpu-limit-mb 1536 --pinned-ratio 1` | 1 layer + 1350 MB of rows | 84 | 4.4 | 18.8 GB |
| From the SSD, half pinned | `--gpu-limit-mb 1536 --offload disk --pinned-ratio 0.5` | 9 layers + 896 MB of rows | 85 | 3.9 | 16.3 GB |

- **On the CPU the device is the host RAM**, so the limit only adds copies: decode falls with
  every streamed layer and memory grows. Run the CPU fully resident; the streaming and pinning
  rows are here to complete the overview.
- **The fp32 KV cache is the fastest format on the CPU** (about 9 % more decode than `q8_0`), at
  this context for no memory.

> [!TIP]
> **Highest performance:** `-k fp32`: 91 tok/s prefill, 10.8 tok/s decode, 13.3 GB.<br>
> **Best compromise:** `--kv-offload disk`: 88 tok/s prefill, 9.6 tok/s decode, 12.4 GB, the least
> memory Gemma 4 E4B runs in here.<br>
> **Lowest hardware:** the smaller Gemma 4 E2B (`gemma-4-E2B-it-Q4_K_M.gguf`) with the default
> flags: 175 tok/s prefill, 17.4 tok/s decode, 8.9 GB. On the CPU neither streaming nor a 4-bit KV
> cache lowers the memory of E4B further.

## Every setting on every model

On the Mac, every completion model with a checkpoint here (Gemma 4 E4B and E2B, SmolLM2 360M,
Qwen3 0.6B, Inkling 2 Mini, and SmolVLM 256M, Gemma 4 E4B and olmOCR 2 7B with an image) answered
the same prompt in every setting above, plus the chunk store, `jacobi` and a batch of 2. The
lossless settings (streaming, pinned rows, the KV cache in a file, the chunk store, `jacobi`, a
batch) gave the same text as the fully resident run, byte for byte; the KV formats, which change
the numbers on purpose, gave a coherent answer with the same content.

The one exception is **pinned rows on Inkling 2 Mini** (and Flint). Pinned rows keep the leading
rows of a dense FFN on the device, the rows every token reads. These models route every token
through a few of 128 experts, so there are no such rows; they refuse `--pinned-ratio` at load.
Their experts are placed one by one instead: the ones that are asked for most on the device, the
next in host RAM, which the device reads in place, and the rest in the model file, from which they
are fetched when a token is routed to them. The answer does not depend on where an expert lies.

The 4-bit KV formats rotate queries, keys and values by a 32-wide Hadamard transform before the
cache is written, and rotate the attention output back. That changes nothing in exact arithmetic
but spreads outlier channels over the block, which shrinks the 4-bit rounding error: without it
Qwen3 0.6B and olmOCR 2 fell into repetition on 3 to 5 of 8 prompts, with it on none.

---

# Testing

```shell
make test              # the hardware-independent core, mirrors the CI coverage job
make test-modalities   # real GPU hardware plus a local .cache/ of GGUF weights
make cover             # coverage profile for the package set CI measures
make lint              # golangci-lint with .golangci.yml
make vuln              # known vulnerabilities the code reaches
```

The rules every test follows are in [`TESTING.md`](TESTING.md), the rules of every change in
[`AGENTS.md`](AGENTS.md), how the packages work together in
[`docs/architecture.md`](docs/architecture.md). `prek install` turns on the checks of
`.pre-commit-config.yaml` before every commit. A vulnerability is reported as
[`SECURITY.md`](SECURITY.md) says. `make test-modalities` needs real hardware and multi-GB weights, which is
why it is not in CI; green tests there are necessary but not sufficient, since a model can load, run
and still produce incoherent output.

---

# ⭐ Features

- **One API for every model kind**: load with `CreateModel`, run with `Create<Result>`, the same
  verbs on the command line.
- **Language and vision-language models**: Gemma, Llama, Qwen (up to Qwen 4), Inkling 2, Mistral 5
  Nano, SmolLM, SmolVLM, olmOCR, from GGUF or safetensors, with speculative decoding and
  grammar-constrained generation.
- **Images and audio in every completion and chat** of a model that has a tower for them, found next
  to the model.
- **Images, speech, embeddings, rankings, extraction, segmentation and tabular models** on the same
  device engine.
- **Built for small devices**: streaming of the layers that do not fit, from RAM or straight from
  the disk, a quantized KV cache, KV parking across model switches and a persistent KV chunk store.
- **Training on the device**: low-rank adapters with gated online learning, and tabular models.
- **An endless memory** per user and group, with exact rollback, audit log, outcome log and gated
  adapter versions.
- **Pure Go, no Cgo.**
