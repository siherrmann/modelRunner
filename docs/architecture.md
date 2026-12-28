# Architecture

How a call gets from the API to the device, and which package owns which part. The rules a change has to keep are in
[AGENTS.md](../AGENTS.md).

```
 cmd/runner ── cmd/cli ──┐          a Go program
                         │               │
                         ▼               ▼
              modelrunner   API interface, *ModelRunner, the loaded models by id
                         │               │
          core/modalities/<modality>     core/memory   the endless memory
          one engine per kind of model        │
                         │  ◄─────────────────┘ runs its turns on core/modalities/llm
        ┌────────────────┼──────────────────┐
        ▼                ▼                  ▼
   core/formats     core/graph         core/media, core/templates
   checkpoints      the forward pass   text, images, audio, chat format
        └────────────────┼
                         ▼
                       gpuer   Metal, CUDA, ROCm, CPU
```

## The way of a call

1. **Open** makes a `*ModelRunner` from `Options`. It loads nothing and touches no device.
2. **CreateModel** validates the `model.Model` by its tags and loads the engine of its kind from `core/modalities`.
   The model stands in the registry under its id; while it loads, it is marked as loading and has no engine.
3. **Create\<Result\>** looks the id up and asks the engine for the interface of the resource (`completer`, `imager`,
   `embedder`, ...). An unknown id is `model.ErrNotFound`, a model of another kind `model.ErrKind`. The facade never
   sees an engine type beyond that interface, so its tests run on fakes.
4. The engine records its forward pass once per shape and replays the compiled program for every step. No kernel is
   launched one by one while a model runs.
5. **DeleteModel** and **Close** wait for the calls still running on an engine before they close it. The calls are
   counted, so no lock is held across a device call.

## Packages

| Package | Owns |
| :--- | :--- |
| `modelrunner` | the `API` interface and its one implementation, one file per resource |
| `model` | the objects and filters of the API with their validator tags, the errors |
| `cmd/cli` | the verb-first command line over the facade, one package per resource |
| `core` | the device context, loading weights to the device, where the KV cache lives |
| `core/modelmanager` | several language models of one host, of which one is loaded |
| `core/modalities` | the engines: `llm`, `vlm`, `diffusion`, `audio`, `tts`, `embed`, `rerank`, `extract`, `segment`, `encoder`, `tabular` |
| `core/formats` | the checkpoint formats behind one extractor interface, and the resolver of tensor names |
| `core/graph` | the program builder, the shared blocks and the layout of the KV cache |
| `core/media`, `core/templates` | tokenizers, image and audio codecs, chat templates |
| `core/training` | the training engine, layered from tensors to the training loop |
| `core/memory` | the endless memory: storage, retrieval, background work, evaluation |
| `core/knowledge` | what the knowledge store of a host needs from a model |

The imports point down this picture. gpuer never imports modelrunner, and modelrunner never imports the applications
built on it; the `depguard` tests check the direction.
