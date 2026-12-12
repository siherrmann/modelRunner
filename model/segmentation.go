package model

// Segmentation is one call of CreateSegmentation: Text split into sentences.
// Create fills Sentences.
//
// Validation tags: cre (segment).
//
// Parameters:
//   - Model: the id of a loaded KIND_SEGMENTATION model.
//   - Text: the text to split.
//   - Threshold: the boundary probability cut (0: the model's default).
//   - Sentences: the sentences in order (filled by create).
type Segmentation struct {
	Model     string     `json:"model" cre:"min1"`
	Text      string     `json:"text" cre:"min1"`
	Threshold float32    `json:"threshold,omitempty" cre:"min0"`
	Sentences []Sentence `json:"sentences,omitempty"`
}

// Sentence is one sentence of a Segmentation: Start and End are byte offsets
// into the text.
type Sentence struct {
	Text  string `json:"text"`
	Start int    `json:"start"`
	End   int    `json:"end"`
}
