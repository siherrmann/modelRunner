package model

// EmbeddingSet is one call of CreateEmbedding: one L2-normalised vector per
// item, in the order of Items. Create fills every item's Vector and Dim.
//
// Validation tags: cre (embed).
//
// Parameters:
//   - Model: the id of a loaded KIND_EMBEDDING model.
//   - Items: what to embed, at least one.
//   - Dim: the width of the vectors: 0 keeps the width of the checkpoint, a
//     smaller one truncates every vector to its first Dim components and
//     normalises it again (Matryoshka); create sets it to the width returned.
type EmbeddingSet struct {
	Model string      `json:"model" cre:"min1"`
	Items []Embedding `json:"items" cre:"min1"`
	Dim   int         `json:"dim" cre:"min0"`
}

// Embedding is one item of an EmbeddingSet and its vector.
//
// Parameters:
//   - Text: the text to embed.
//   - Image, Audio (EmbeddingGemma): an image or audio file embedded with the
//     text, or alone.
//   - Vector: the embedding (filled by create).
type Embedding struct {
	Text   string    `json:"text,omitempty"`
	Image  string    `json:"image,omitempty"`
	Audio  string    `json:"audio,omitempty"`
	Vector []float32 `json:"vector,omitempty"`
}
