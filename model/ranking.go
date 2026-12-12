package model

// Ranking is one call of CreateRanking: Documents scored against Query.
// Create fills Results, best first.
//
// Validation tags: cre (rank).
//
// Parameters:
//   - Model: the id of a loaded KIND_RANKING model.
//   - Query: what the documents are scored against.
//   - Documents: the texts to score, at least one.
//   - Results: every document with its score and its index in Documents.
type Ranking struct {
	Model     string        `json:"model" cre:"min1"`
	Query     string        `json:"query" cre:"min1"`
	Documents []string      `json:"documents" cre:"min1"`
	Results   []RankedEntry `json:"results,omitempty"`
}

// RankedEntry is one scored document of a Ranking.
type RankedEntry struct {
	Index    int     `json:"index"`
	Document string  `json:"document"`
	Score    float32 `json:"score"`
}

// Classification is one call of CreateClassification: the label scores of
// one text. Create fills Logits.
//
// Validation tags: cre (classify).
//
// Parameters:
//   - Model: the id of a loaded KIND_RANKING model with a classification
//     head.
//   - Text: the text to classify.
//   - Logits: the raw score of each label the checkpoint was trained with.
type Classification struct {
	Model  string    `json:"model" cre:"min1"`
	Text   string    `json:"text" cre:"min1"`
	Logits []float32 `json:"logits,omitempty"`
}
