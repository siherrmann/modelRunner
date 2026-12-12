# core/modalities/embed

Embedding pipeline (`embed.EmbedPipeline`, `embed.NewEmbedPipeline(platform, modelPath)`).

* **BERT-family checkpoints** (`encoder.LoadedModel`): unchanged, one text at a time.
* **EmbeddingGemma 2** (text, code, images, audio, mixed; 768d): ONE execution path, the *batched, packed* forward
  in `gemma2Batch.go`, executed as a **compiled program** (HIP graph on ROCm, CUDA graph on CUDA, Indirect Command
  Buffer on Metal; the CPU replays the op list through its kernel registry). There is no per-item/sequential path,
  no `Fast` flag (removed W20) and no eager path (removed W22; the last debug switches `EMBED_EAGER/OPTIME/NODEDUP/GEMM/ATTN` went in W31).

## The batched path (`gemma2Batch.go`, `gemma2Program.go`; platform independent)

`EmbedPipeline.CreateEmbedding` -> `gemma2Embedder.EmbedBatch` -> `gemma2Batch.embedItems`:

1. **Tokenize** all inputs (text-only inputs on all cores; inputs with media serially, because that lazily loads the
   vision/audio towers).
2. **De-duplicate** identical token sequences (text-only inputs); a duplicate is embedded once.
3. **Sort by length, pack padding-free**: sequences of one batch are concatenated on the token axis (`packUnit`),
   batch size `EmbedPipeline.MaxBatchTokens` (0 = 4096 tokens; an input longer than that gets a batch of its own, up to
   32768 tokens per input, longer is a clear error). Buffers grow on demand.
4. **Shape bucket + compiled program** (W22): a batch is padded to a *shape* `(T, S)` (tokens up to a multiple of 16
   by one dummy `<pad>` sequence, sequences up to the next power of two >= 8; padding sequences have length 0 and
   padding attention tiles have count 0, so real sequences are bit-unaffected). The layer sequence of a shape is
   recorded once through `backend.Rec` (MathEngine ops over buffer slots), compiled by the
   driver (`Rec.Build`) and cached (`gemma2Batch.progs`). Per batch the host does ONE host->device copy
   of all structural int32 data (`bStruct`: ids, positions, sequence and tile boundaries; layout `egStructLayout`)
   and replays two programs (lookup, then the layers up to the normalised vectors) + one device-to-device copy of
   the result rows. Nothing but buffer addresses and shape-derived scalars is baked into a program.
   Coder corpus (19 433 atoms): 398 batches use **17 programs**; building them costs 0.04 s in total.
5. **Pipeline**: all batches are enqueued back to back, no host/device sync until the single read-back at the end.
6. **Media**: images/audio run through their towers per input *between* the lookup program and the layer program (a
   device sync there); the soft-token rows are written into the packed embedding rows, so media inputs use exactly the
   same compiled layers.
7. Layers, final norm, mean pool (commutes with the linear projection), 512->768 projection (fp32 kernel), L2 norm.

Context cancellation is checked between batches. `EmbedPipeline.LastStats` holds the phase timings and the number of
programs compiled by the Run.

## Platform ops (T6a, 2026-10-31)

The embedder owns NO kernels and NO platform interface any more (the former `egplatform*`, `egkernels.*`, `egblas.go`, `egicb.go` are
gone; copies in `_quarantine/t6a-2026-10-31/`). It records the layer sequence through the generic recorder `backend.Rec`
(`gemma2Program.go`) using shared `MathEngine` ops (`gpuer/backend/mathAct.go`): `CastToAct`, `RMSNormToAct`, `RMSNormAddToAct`,
`RoPEInvFreq`, `QKVPrep`, `GeGLUConcatAct`, `GeGLUAct`, `VarlenAttentionAct`, `GemmAct`, `EmbeddingLookupScaled`, `SegmentMeanPool`,
`SegmentMatMul`, `L2NormRows`, plus the existing `RMSNorm`. `engine.ActivationDType()` is the "half" tensor type (fp16 on the GPUs, fp32
on the CPU); the program is compiled by the driver (`backend.Program.Build`: HIP/CUDA graph, Metal ICB, CPU replay). hipBLAS/cuBLAS
`GemmEx` is a property of the platform's `GemmAct`. Design: `baseline/T6-design.md`.

| platform | act dtype | kernels | GEMM | compiled path | status |
|---|---|---|---|---|---|
| ROCm (gfx1201) | fp16 | `platform/rocm/shaders/act.hip` (WMMA attention hd 256/512; kernel GEMM + attention only on gfx12) | hipBLAS `GemmEx` | HIP graph | tested |
| CPU | fp32 | `platform/cpu/math/kernels_embedgemma.go` + `mathAct.go` | fp32 AVX2 | replay through the registry | tested |
| CUDA | fp16 | `platform/cuda/shaders/act.cu` | cuBLAS `GemmEx` | CUDA graph | written, never compiled; PTX not rebuilt -> ops report "not loaded" |
| Metal | fp16 | `platform/metal/math/shaders/act.metal` | `gemm_wmma_f16_kernel` | ICB (`platform/metal/programICB.go`, sketch) | UNTESTED |

## Measured: compiled vs eager, unified vs specialised (ROCm, RX 9070 XT, gpuer/coder 19 433 atoms)

Median of 3 runs per measurement (3 alternations, machine otherwise idle), details in `baseline/W22-report.md`.

| variant | 19 433 atoms | single-text latency |
|---|---|---|
| **HIP graph (default)** | **8.89 s** (2 186 atoms/s) | **4.6-4.7 ms** |
| eager launches (measured in W22, switch removed W31) | 9.05-9.08 s | 5.2-5.5 ms |
| unified `varlen_attention_f16_kernel` (runtime head width, one LDS tile) | 8.84-8.88 s | |
| specialised `eg_attn_wmma_{256,512}_kernel` (measured in W22, switch removed W31) | 8.88 s | |
| unified `gemm_wmma_f16_kernel` WMMA (measured in W22, switch removed W31) | 18.8 s embed (**2.1x slower**) | |

Consequences: the graph is the default (2 % faster in throughput, 12 % lower single-text latency); the unified
attention costs nothing once both instantiations share one LDS tile (with two separate LDS tiles it was 4.6 % slower:
lower occupancy); the **only remaining platform deviation** is the GEMM on ROCm/CUDA: hipBLAS (tuned) is 2.1x
faster than the unified `gemm_wmma_f16_kernel`, so ROCm and CUDA keep the vendor library behind the same
`GemmAct` op, CPU and Metal use `gemm_wmma_f16_kernel`. (For CUDA no number exists: nothing was ever run.)
The unified GEMM is correct (cosine vs CPU >= 0.999994 on all 19 433 atoms) but is a straightforward kernel straight
from global memory; an LDS-tiled version is open work.

## Tests

`go test -timeout 300s ./core/modalities/embed/` (synthetic CPU checkpoints, shape buckets, struct layout, ICB recording
with a fake driver). With the real checkpoint in `.cache/embeddinggemma-2`: `CODER_E2E=1 ... -run TestGemma2Embedder_Embed`
(PyTorch parity for text/code/image/audio on CPU and the GPU platform), `-run TestGemma2BatchPlatformsAgree` (CPU vs GPU
platform on real texts, a duplicate, a >513-token sliding-window text and a >4096-token text; cosine >= 0.999).  (the compiled-vs-replay test went with the eager path in W31).

