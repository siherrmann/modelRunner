// Package encoder is the shared bidirectional-encoder foundation for
// BERT/DeBERTa-family checkpoints: embedding models, cross-encoder
// rerankers/classifiers, and GLiNER-style extractors all load through the
// same weight layout and tokenizer here, differing only in which head runs
// on top of the pooled/per-token hidden state. It is a parallel foundation
// to modelrunner/modalities/llm, not an extension of it -- a bidirectional
// encoder has no KV cache, no autoregressive decode loop, no RoPE, and uses
// LayerNorm+GELU blocks rather than RMSNorm+SwiGLU, so reusing llm's
// decoder-shaped resolver/graph-builder would mean threading a fifth
// architecture branch through code that already assumes none of that is
// true. See modelrunner's media/text/wordpiece.go for the tokenizer half
// of this foundation.
//
// Only plain-BERT-shaped blocks (absolute/learned position embeddings,
// ordinary self-attention) are supported so far. DeBERTa's disentangled/
// relative attention is a materially different mechanism -- formats'
// safetensors extractor already tags it as a distinct "deberta" architecture
// (see isDebertaFamilyModelType) specifically so this package, and anything
// built on it, can refuse it loudly rather than silently mis-running a
// DeBERTa checkpoint through the plain-BERT layout.
package encoder
