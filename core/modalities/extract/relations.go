package extract

import (
	"fmt"
	"strings"
)

const (
	RELATION_EXTRACTION_PROMPT = "Extract relationships between entities from the text: " // TODO: add info
)

// relationExtractionPrompt is GLiNERRelationExtractor's own default prompt
// template (gliner.multitask.relation_extraction.GLiNERRelationExtractor.prompt).

// Relation is one extracted (source, relation, target) triple -- an edge
// between two of the entities (nodes) ExtractEntities finds.
type Relation struct {
	Source   string
	Relation string
	Target   string
	Score    float32

	// HeadIdx/TailIdx are the positions of Source/Target in the entity list the relation was scored for (CreateExtraction fills them on both paths).
	HeadIdx, TailIdx int
}

// TODO: add comment
func entityText(words []string, e EntitySpan) string {
	var sb strings.Builder
	for wi := e.Start; wi <= e.End; wi++ {
		if wi > e.Start {
			sb.WriteByte(' ')
		}
		sb.WriteString(words[wi])
	}
	return sb.String()
}

// TODO: add comment
func (g *LoadedGliner) ExtractRelations(text string, entityLabels, relationTypes []string, nerThreshold, relThreshold float32) ([]Relation, error) {
	entities, words, err := g.ExtractEntities(text, entityLabels, nerThreshold)
	if err != nil {
		return nil, fmt.Errorf("extract: ExtractRelations: stage 1 (NER): %w", err)
	}

	seen := make(map[string]bool)
	var uniqueEntities []string
	for _, e := range entities {
		t := entityText(words, e)
		if !seen[t] {
			seen[t] = true
			uniqueEntities = append(uniqueEntities, t)
		}
	}
	if len(uniqueEntities) == 0 {
		return nil, nil
	}

	var relationLabels []string
	for _, rel := range relationTypes {
		for _, ent := range uniqueEntities {
			relationLabels = append(relationLabels, ent+" <> "+rel)
		}
	}

	prompt := RELATION_EXTRACTION_PROMPT + " \n " + text
	spans, promptWords, err := g.ExtractEntities(prompt, relationLabels, relThreshold)
	if err != nil {
		return nil, fmt.Errorf("extract: ExtractRelations: stage 2 (relations): %w", err)
	}

	relations := make([]Relation, 0, len(spans))
	for _, s := range spans {
		source, relation, ok := strings.Cut(s.Label, "<>")
		if !ok {
			continue
		}
		relations = append(relations, Relation{
			Source:   strings.TrimSpace(source),
			Relation: strings.TrimSpace(relation),
			Target:   entityText(promptWords, s),
			Score:    s.Score,
		})
	}
	return relations, nil
}
