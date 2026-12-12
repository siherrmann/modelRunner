package embedder

// Options of Open. Only Dir is required.
type Options struct {
	// Platform is "auto" (default), "cpu", "rocm", "cuda" or "metal".
	Platform string
	// Dir is the EmbeddingGemma 2 checkpoint folder (config.json + safetensors).
	Dir string
	// DocPrefix / QueryPrefix / SimilarPrefix are put in front of every text of Docs / Queries / Similar. "" selects the model's documented prefix
	// (embed.PrefixDocument, embed.PrefixSearchQuery, embed.PrefixSentenceSimilar); use NoPrefix for none.
	DocPrefix, QueryPrefix, SimilarPrefix string
	// Batch is the number of texts per pipeline call (0: 8192).
	Batch int
}

// NoPrefix as a prefix option means "no prefix at all" (the empty string means "the model's default").
const NoPrefix = "\x00none"

// DefaultDim is the vector length of EmbeddingGemma 2 (768); Dim() reports the length the pipeline really returned once a text has been embedded.
const DefaultDim = 768

// DefaultBatch is the number of texts per pipeline call.
const DefaultBatch = 8192
