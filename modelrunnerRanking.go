package modelrunner

import (
	"context"
	"fmt"

	"github.com/siherrmann/modelrunner/core/modalities/rerank"
	"github.com/siherrmann/modelrunner/model"
)

// ranker is a loaded cross-encoder that scores documents against a query.
type ranker interface {
	CreateRanking(ctx context.Context, in rerank.RerankInput) ([]rerank.RerankResult, error)
}

// loadRanking loads the cross-encoder checkpoint at m.Path with its
// classification head; it ranks and classifies.
func (mr *ModelRunner) loadRanking(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p := rerank.NewRerankPipeline(mr.o.Platform, m.Path)
	if err := p.Load(); err != nil {
		return nil, fmt.Errorf("load ranking %s: %w", m.Path, err)
	}
	return p, nil
}

// CreateRanking scores the documents of r against its query on the model
// r.Model; Results hold every document, best first.
func (mr *ModelRunner) CreateRanking(ctx context.Context, r *model.Ranking) (*model.Ranking, error) {
	if err := model.Validate(r, model.TAG_CREATE); err != nil {
		return nil, err
	}
	rk, done, err := engineOf[ranker](mr, r.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	res, err := rk.CreateRanking(ctx, rerank.RerankInput{Query: r.Query, Documents: r.Documents})
	if err != nil {
		return nil, fmt.Errorf("create ranking on model %q: %w", r.Model, err)
	}
	out := *r
	out.Results = make([]model.RankedEntry, len(res))
	for i, e := range res {
		out.Results[i] = model.RankedEntry{Index: e.Index, Document: e.Document, Score: e.Score}
	}
	return &out, nil
}
