# modelrunner

[![Go Reference](https://pkg.go.dev/badge/github.com/siherrmann/modelrunner.svg)](https://pkg.go.dev/github.com/siherrmann/modelrunner)
[![Go Coverage](https://github.com/siherrmann/modelrunner/wiki/coverage.svg)](https://raw.githack.com/wiki/siherrmann/modelrunner/coverage.html)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/siherrmann/modelrunner/blob/master/LICENSE)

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
| `KVOffloadDisk` | back the KV cache with a memory-mapped file, so the context is bounded by the disk | device memory |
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
name of the path). What belongs to one model is a field of it: `Projector` (the mmproj of a
vision-language model), `RelationPath` (a GLiREL checkpoint), `ControlNet`, `Adapter` and
`AdapterScale`, `WeightQuant` (`q4_k` quantizes a full-precision checkpoint on load), `KVQuant`,
`PinnedRatio`, `ContextLength`, `KVBudgetBytes`, `MaxBatch`, the `LoRA*` branch and `BlockSize` and
`BlockSteps` of a block-diffusion checkpoint, which does not store them. `UpdateModel`
swaps the adapter without a reload. `Get` and `List` fill the status (`Architecture`, `Active`,
`Loading`, `Err`). `DeleteModel` waits for the calls running on the model.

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
vision-language model) and its own budget and sampling. `Speculative` picks the decode strategies
(`auto`, `brain`, `jacobi`, `off`). With `User` set the completion reads and extends that user's
endless memory. Grammar-constrained generation stays in `core/modalities/llm` (`llm.Command`).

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
| `--kv-offload` | `memory` or `disk` (a scratch file the system pages in) | `memory` |
| `--chunk-store`, `--chunk-store-max-gb`, `--chunk-store-host-mb`, `--chunk-store-direct` | the persistent KV chunk store | off |
| `--memory-dir` | the folder of the endless memory | none |
| `-v, --verbose` | progress on stderr | off |
| `-o, --output` | `table`, `json`, `id` | `table` |

## Examples

```shell
# Text, streamed; a batch of prompts; a vision-language model
runner create completion -m gemma.gguf -t "Explain the KV cache in one sentence."
runner create completion -m gemma.gguf -t "Hello" -t "Bonjour" -n 32 -o json
runner create completion -m gemma.gguf --projector mmproj.gguf --image photo.jpg -t "What is in the picture?"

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

What loads today, by kind. A model whose checkpoint is listed here was run on this machine for the
tables below; the others are covered by the tests named in [`tests/`](tests).

| Kind | Architecture | Checkpoints | Formats |
| :--- | :--- | :--- | :--- |
| Completion | Gemma 4 (E2B, E4B, with per-layer embeddings) | `gemma-4-E2B-it`, `gemma-4-E4B-it` | GGUF, safetensors (`q4_k` on load) |
| Completion | Llama family: Llama, Mistral, Qwen 2 and 3, SmolLM 2, Phi | `SmolLM2-360M-Instruct`, `Qwen3-0.6B` | GGUF, safetensors |
| Completion | Qwen 3.5 hybrid (gated DeltaNet plus attention) | Qwen3.8-27B, Ternary Bonsai 2 27B (`pq2_0`, Hadamard-folded) | GGUF |
| Completion | Inkling 2 (looped routed experts) | `Inkling-2-Mini` | GGUF |
| Completion | Qwen 4 MoE (hyper-connections, n-gram embeddings, gated DeltaNet, QSA sparse attention) | `Qwen4-35B-A3B-FP8`, `T-Qwen4-35B-A3B-GGUF` (TernaryNet: experts native `t3_2`/`p5_1`, Hadamard-folded) | safetensors (FP8; experts `q4_1` on load), GGUF (two-file split) |
| Completion | Flint (routed experts) | synthetic checkpoints in the tests | GGUF |
| Completion | Block diffusion (`a2d-` checkpoints) | `Qwen3-0.6B-diffusion-bd3lm` | safetensors (`BlockSize`, `BlockSteps`) |
| Completion + image | SmolVLM | `SmolVLM-256M-Instruct` + mmproj | GGUF |
| Completion + image | olmOCR 2 / Qwen2.5-VL | `olmocr-2-7b-1025` + mmproj | GGUF, safetensors |
| Completion + image | Gemma 4 vision | `gemma-4-E4B-it` + mmproj | GGUF, safetensors |
| Image | Stable Diffusion 1.5 (ControlNet, adapters), SDXL, FLUX | `v1-5-pruned`, `segmind tiny-sd` | GGUF, safetensors, diffusers |
| Transcription | FastConformer CTC, Nemotron 3.5 RNNT | `parakeet-ctc-0.6b`, `nemotron-3.5-asr-streaming-0.6b` | GGUF |
| Speech | Kyutai Pocket TTS | `pocket-tts` | safetensors |
| Embedding | BERT family, EmbeddingGemma | `all-MiniLM-L6-v2` | safetensors |
| Ranking, classification | BERT-family cross-encoders | `ms-marco-MiniLM-L6-v2` | safetensors |
| Extraction | GLiNER (DeBERTa v3), GLiREL | `gliner_small-v2.1`, `glirel_beta` | safetensors |
| Segmentation | SaT (XLM-RoBERTa) | `sat-3l-sm` | safetensors |
| Prediction | tabular MLP | trained by `CreatePredictor` | modelrunner's own |

---

# 📊 Settings on the Mac

What every load setting costs and buys, measured on an Apple M2 Pro (32 GB unified memory) with
Gemma 4 E4B (`gemma-4-E4B-it-Q4_K_M.gguf`; 42 layers, 2.3 GB of layer weights beside the
per-layer embeddings) through `runner bench completion --batches 1 -n 64`. Prefill is the
361-token prompt, decode the mean of the 39-, 109- and 361-token prompts. Every row ran twice,
the second time in reverse order, because this machine slows down as it heats up; the numbers
are the mean. Memory is the peak footprint of the process, which on unified memory includes what
the device holds.

| Setting | Flags | Layers on the device | Prefill (tok/s) | Decode (tok/s) | Memory |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Fully resident | (default) | 42 / 42 | 295 | 34.7 | 7.0 GB |
| KV cache fp32 | `-k fp32` | 42 / 42 | 301 | 35.0 | 7.5 GB |
| KV cache 4 bit | `-k q4_0` / `-k q4_1` | 42 / 42 | 290 | 33.6 | 7.4 GB |
| KV cache in a file | `--kv-offload disk` | 42 / 42 | 295 | 34.4 | 5.7 GB |
| Weights streamed from RAM | `--gpu-limit-mb 2048` | 35 / 42 | 284 | 32.2 | 6.5 GB |
| | `--gpu-limit-mb 1536` | 25 / 42 | 295 | 32.1 | 6.9 GB |
| | `--gpu-limit-mb 1024` | 16 / 42 | 294 | 32.2 | 7.4 GB |
| Weights streamed from the SSD | `--gpu-limit-mb 2048 --offload disk` | 35 / 42 | 295 | 32.4 | 5.8 GB |
| | `--gpu-limit-mb 1536 --offload disk` | 25 / 42 | 295 | 32.3 | 5.2 GB |
| Weights streamed, KV cache in a file | `--gpu-limit-mb 1024 --offload disk --kv-offload disk` | 16 / 42 | 290 | 32.1 | 4.2 GB |

Pinned rows, measured in the same series against the same limit:

| Setting | Flags | On the device | Decode (tok/s) | Memory |
| :--- | :--- | :--- | ---: | ---: |
| No pinned rows | `--gpu-limit-mb 1536` | 25 layers | 32.0 | 7.0 GB |
| Half the FFN rows pinned | `--gpu-limit-mb 1536 --pinned-ratio 0.5` | 9 layers + 896 MB of rows | 31.9 | 8.7 GB |
| All FFN rows pinned | `--gpu-limit-mb 1536 --pinned-ratio 1` | 1 layer + 1350 MB of rows | 31.4 | 9.8 GB |
| From the SSD, half pinned | `--gpu-limit-mb 1536 --offload disk --pinned-ratio 0.5` | 9 layers + 896 MB of rows | 32.2 | 5.1 GB |

What the numbers say:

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
  1.7 GB more. They are for devices that copy streamed layers over PCIe.
- **The persistent KV chunk store** (`--chunk-store DIR`) reuses whole chunks of 256 tokens: the
  second run of an 873-token prompt took 768 tokens from the store and prefilled in 0.58 s
  instead of 3.1 s.

## Every setting on every model

Each model answered the same prompt greedily (40 tokens) in every setting, with an image for the
vision-language models; the chunk store answered a 1000-token prompt twice. ✓ means the setting
works and answers as it should:

- **Lossless settings** (streaming, pinned rows, the KV cache in a file, the chunk store, a
  batch): the same text as the fully resident run, byte for byte. The second chunk-store run took
  1536 to 2304 tokens from the store, the vision models included.
- **KV formats**, which change the numbers on purpose: a coherent answer with the same content.
  `fp32` is the reference the default `q8_0` approximates, so where the two differ, `fp32` is the
  more exact run.

— means the setting does not apply to the model.
The streamed runs kept between 25 % and 75 % of the layers on the device.

| Model | Stream from RAM / SSD | Pinned rows | KV `q4_1` | KV `fp32` | KV in a file | Chunk store | `jacobi` | Batch of 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 4 E4B | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Gemma 4 E2B | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| SmolLM2 360M | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Qwen3 0.6B | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Inkling 2 Mini | ✓ | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| SmolVLM 256M + image | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Gemma 4 E4B + image | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| olmOCR 2 7B + image | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

- **Pinned rows on routed experts (—):** pinned rows keep the leading rows of a dense FFN on the
  device, the rows every token reads. Inkling 2 (and Flint) route every token through a few of 128
  experts, so there are no rows every token reads; such a model refuses `--pinned-ratio` at load
  and streams its layers whole.
- **4-bit KV cache:** before the cache is written, queries, keys and values are rotated by a
  32-wide Hadamard transform and the keys are centred on their projection bias; the attention
  output is rotated back. In exact arithmetic this changes nothing (a rotation keeps dot products,
  and a shift common to all keys cancels in the softmax), but it spreads outlier channels over the
  block and so shrinks the 4-bit rounding error. Without it Qwen3 0.6B and olmOCR 2 fell into
  repetition on 3 to 5 of 8 prompts; with it on none.
- **`jacobi` and batches:** a speculative round and a batch give every sequence the same text as
  running it alone, bit for bit. The batched GEMV rounds a row exactly as the one-row GEMV does,
  and the decode attention splits a row's keys by that row's own length, not by the batch. Over 8
  prompts on Gemma 4 E4B, `jacobi` and a batch of 8 both matched the plain runs on all 8. This holds
  up to 16 rows a step. A larger batch runs its projections as a matrix multiplication, whose sums
  run in another order, so a near tie can flip a token there.
- **Vision-language models** take `jacobi` and the chunk store like the text models. The store
  keys an image by its embedding, so a cached image is reused only for the same image.
- **Flint and Qwen 3.5 hybrid were not run here**, for lack of a checkpoint on this machine.
  - Flint has no layer-by-layer graph, so it has to fit: a streamed generation fails with an
    error.
  - Qwen 3.5 streams and pins rows. Its recurrent state stays in device memory under
    `--kv-offload disk`. Every driver (Metal, CUDA, ROCm, CPU) skips a padded row, so a batch
    reuses its rows' chunks and `jacobi` takes back a rejected guess from the recurrent state. On a
    random-weight Qwen 3.5 checkpoint on Metal, a ragged batch, `jacobi` and rows resuming from the
    prefix cache gave every sequence the same text as running it alone; a real checkpoint is still
    to be checked.

## Other platforms

Prefill and decode throughput without speculative decoding (`--speculative off`), a shared
~140-token prompt and 24-48 generated tokens per run (`runner bench completion` measures the same):

| Model | Platform | Prefill (tok/s) | Decode (tok/s) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Gemma-4 E4B (Q4_K_M) | ROCm | 497.2 | 59.9 | hipBLAS unavailable, custom GEMM fallback |
| Gemma-4 E4B (Q4_K_M) | CPU | 104.0 | 15.0 | |
| Qwen3.8-27B (Q4_0) | ROCm | 90.2 | 7.3 | requantized to Q4_K at load; the K-quant GEMV path is slow on ROCm without hipBLAS |
| Qwen3.8-27B (Q4_0) | CPU | 15.8 | 2.9 | |
| Ternary Bonsai 2 27B (PQ2_0, Hadamard-folded) | ROCm | 142.6 | 44.0 | hipBLAS unavailable, custom GEMM fallback |
| Ternary Bonsai 2 27B (PQ2_0, Hadamard-folded) | CPU | 16.5 | 3.5 | |

---

# Testing

```shell
make test              # the hardware-independent core, mirrors the CI coverage job
make test-modalities   # real GPU hardware plus a local .cache/ of GGUF weights
make cover             # coverage profile for the package set CI measures
```

The rules every test follows are in [`TESTING.md`](TESTING.md), the rules of every change in
[`AGENTS.md`](AGENTS.md). `make test-modalities` needs real hardware and multi-GB weights, which is
why it is not in CI; green tests there are necessary but not sufficient, since a model can load, run
and still produce incoherent output.

---

# ⭐ Features

- **One API for every model kind**: load with `CreateModel`, run with `Create<Result>`, the same
  verbs on the command line.
- **Language and vision-language models**: Gemma, Llama, Qwen, SmolLM, SmolVLM, olmOCR, from GGUF
  or safetensors, with speculative decoding and grammar-constrained generation.
- **Images, speech, embeddings, rankings, extraction, segmentation and tabular models** on the same
  device engine.
- **Built for small devices**: streaming of the layers that do not fit, from RAM or straight from
  the disk, a quantized KV cache, KV parking across model switches and a persistent KV chunk store.
- **Training on the device**: low-rank adapters with gated online learning, and tabular models.
- **An endless memory** per user and group, with exact rollback, audit log, outcome log and gated
  adapter versions.
- **Pure Go, no Cgo.**
