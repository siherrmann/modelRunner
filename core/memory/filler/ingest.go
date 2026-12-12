package filler

import (
	"context"
	"fmt"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// Bulk document ingest (ex store/ingest.go, W5.1): documents are woven into blocks in parallel and stored into a Scope (global corpus or a
// principal's store) in document order. The types Document, WeaveFunc and IngestStats live in models (Scope.IngestHook uses Document).

// Documents is the administrative form (no principal check).
func Documents(sc *store.Scope, docs []models.Document, weave models.WeaveFunc, workers int) (models.IngestStats, error) {
	return DocumentsBy(sc, 0, docs, weave, workers)
}

// DocumentsBy is Documents recording member (Manager.MemberID) as the author of the stored blocks.
func DocumentsBy(sc *store.Scope, member uint32, docs []models.Document, weave models.WeaveFunc, workers int) (models.IngestStats, error) {
	if workers <= 0 {
		workers = 4
	}
	t0 := time.Now()
	type woven struct {
		doc models.Document
		bl  []*models.Block
		err error
	}
	out := make([]chan woven, len(docs))
	sem := make(chan struct{}, workers)
	for i := range docs {
		out[i] = make(chan woven, 1)
		go func(i int) {
			sem <- struct{}{}
			bl, err := weave(docs[i])
			<-sem
			out[i] <- woven{docs[i], bl, err}
		}(i)
	}
	var st models.IngestStats
	for i := range docs {
		w := <-out[i]
		if w.err != nil {
			return st, fmt.Errorf("scope: weave %s: %w", w.doc.ID, w.err)
		}
		added, _, refs, err := sc.ReplaceSourceRefsBy(member, w.doc.ID, w.doc.Version, w.bl)
		if err != nil {
			return st, err
		}
		if sc.IngestHook != nil {
			sc.IngestHook(w.doc, refs, w.bl)
		}
		st.Docs++
		st.Blocks += len(w.bl)
		st.NewBlocks += added
		for _, b := range w.bl {
			st.Tokens += int64(b.N())
		}
	}
	st.Elapsed = time.Since(t0)
	st.TokensPerSec = float64(st.Tokens) / st.Elapsed.Seconds()
	return st, nil
}

// Into bulk-ingests documents into the target ("global" or a principal): weaving runs in parallel, storage is serialised in document order, versions
// replace older versions of the same document exactly.
func Into(c *store.Context, target string, docs []models.Document, weave models.WeaveFunc, workers int) (models.IngestStats, error) {
	sc, err := c.WriteScope(target)
	if err != nil {
		return models.IngestStats{}, err
	}
	return DocumentsBy(sc, c.Writer(target), docs, weave, workers)
}

// IngestGlobal bulk-ingests documents into the global scope (global-writer role).
func IngestGlobal(c *store.Context, docs []models.Document, weave models.WeaveFunc, workers int) (models.IngestStats, error) {
	return Into(c, "global", docs, weave, workers)
}

// IngestGlobal stores documents in the global scope: tokens only, the model is not involved (so ingest runs at tokenizer speed).
func (f *Filler) IngestGlobal(_ context.Context, docs []models.Document) (models.IngestStats, error) {
	gc, err := f.Mgr.Context(models.Principal{Roles: append([]string{models.RoleGlobalWriter}, f.Roles...)})
	if err != nil {
		return models.IngestStats{}, err
	}
	st, err := IngestGlobal(gc, docs, f.weaveGlobal, 1)
	f.mu.Lock()
	f.stats.GlobalBlocks += st.NewBlocks
	f.mu.Unlock()
	return st, err
}

// IngestInto weaves documents into the store of the principal pid through the request context c (the user needs the writer role there).
func (f *Filler) IngestInto(c *store.Context, pid string, docs []models.Document) (models.IngestStats, error) {
	return Into(c, pid, docs, f.Weave, 1)
}
