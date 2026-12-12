package model

// ExtractionSet is one call of CreateExtraction: the entities (and, with
// Relations, the relations between them) of each item, in the order of
// Items. Create fills every item's results.
//
// Validation tags: cre (extract).
//
// Parameters:
//   - Model: the id of a loaded KIND_EXTRACTION model.
//   - Items: the texts, at least one.
//   - Labels: the entity labels to look for, at least one.
//   - Threshold: the entity score cut (0 = 0.5).
//   - Relations, RelationThreshold: the relation types to look for between
//     the entities and their score cut (0 = 0.5); none: no relations.
type ExtractionSet struct {
	Model             string       `json:"model" cre:"min1"`
	Items             []Extraction `json:"items" cre:"min1"`
	Labels            []string     `json:"labels" cre:"min1"`
	Threshold         float32      `json:"threshold,omitempty" cre:"min0"`
	Relations         []string     `json:"relations,omitempty"`
	RelationThreshold float32      `json:"relationThreshold,omitempty" cre:"min0"`
}

// Extraction is one text of an ExtractionSet and what was found in it.
type Extraction struct {
	Text      string     `json:"text"`
	Entities  []Entity   `json:"entities,omitempty"`
	Relations []Relation `json:"relations,omitempty"`
}

// Entity is one span of a text with its label: Start and End are byte
// offsets into the text.
type Entity struct {
	Text  string  `json:"text"`
	Label string  `json:"label"`
	Start int     `json:"start"`
	End   int     `json:"end"`
	Score float32 `json:"score"`
}

// Relation is one typed edge between two entities of a text, which Head and
// Tail index in its Entities.
type Relation struct {
	Head  int     `json:"head"`
	Tail  int     `json:"tail"`
	Type  string  `json:"type"`
	Score float32 `json:"score"`
}
