package extract

import (
	"fmt"
	"math"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

type batchGlirel struct {
	rt   *batchRT
	enc  *batchEnc
	lstm *batchLSTM
}

// RelInput is one text with its entity spans (word indices, as ExtractEntities returns them) for ExtractRelationsMany.
type RelInput struct {
	Text     string
	Entities []EntityRef
}

func (g *LoadedGlirel) initBatch() error {
	if g.fast != nil {
		return nil
	}
	rt, err := newBatchRT(g.Model.Ctx(), g.Model.Engine())
	if err != nil {
		return err
	}
	rt.stats = &g.BatchStats
	enc, err := rt.newBatchEnc(g.Model)
	if err != nil {
		return err
	}
	ls, err := rt.newBatchLSTM(g.lstmFwd, g.lstmBwd)
	if err != nil {
		return err
	}
	g.fast = &batchGlirel{rt: rt, enc: enc, lstm: ls}
	g.wordIDs = map[string][]int32{}
	return nil
}

func (g *LoadedGlirel) closeBatch() {
	if g.fast == nil {
		return
	}
	g.fast.rt.close() // programs first: they point at the buffers freed below
	g.fast.enc.close()
	g.fast.lstm.close(g.Model.Driver())
	g.fast = nil
}

func (g *LoadedGlirel) tokenizeWord(w string) ([]int32, error) {
	if ids, ok := g.wordIDs[w]; ok {
		return ids, nil
	}
	ids, err := g.Model.TokenizeRaw(w)
	if err != nil {
		return nil, err
	}
	g.wordIDs[w] = ids
	return ids, nil
}

func (g *LoadedGlirel) buildRelationPromptCached(text string, relIDs [][]int32) (tokenIDs, wordsMask []int32, words []string, err error) {
	tokenIDs = append(tokenIDs, g.Model.ClsID())
	wordsMask = append(wordsMask, 0)
	for _, ids := range relIDs {
		tokenIDs = append(tokenIDs, g.cfg.RelTokenIndex)
		wordsMask = append(wordsMask, 0)
		for _, id := range ids {
			tokenIDs = append(tokenIDs, id)
			wordsMask = append(wordsMask, 0)
		}
	}
	tokenIDs = append(tokenIDs, g.cfg.SepMarkerIndex)
	wordsMask = append(wordsMask, 0)
	words = splitWords(text)
	for wi, word := range words {
		wordIDs, err := g.tokenizeWord(word)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("extract: tokenize word %q: %w", word, err)
		}
		if len(wordIDs) == 0 {
			return nil, nil, nil, fmt.Errorf("extract: word %q produced no subtokens", word)
		}
		for si, id := range wordIDs {
			tokenIDs = append(tokenIDs, id)
			if si == 0 {
				wordsMask = append(wordsMask, int32(wi+1))
			} else {
				wordsMask = append(wordsMask, 0)
			}
		}
	}
	tokenIDs = append(tokenIDs, g.Model.SepID())
	wordsMask = append(wordsMask, 0)
	return tokenIDs, wordsMask, words, nil
}

type relSeq struct {
	ids, wm []int32
	words   []string
	ents    []EntityRef
	itemIdx int
}

// ExtractRelationsMany is ExtractRelationsForSpans for many texts at once (padding-free packed batches sorted by length, one sync
// per batch). Items with fewer than two entities yield no relations, exactly as in the standard path. Result index-aligned with items.
func (g *LoadedGlirel) ExtractRelationsMany(items []RelInput, relationTypes []string, threshold float32, opt BatchOptions) ([][]Relation, error) {
	if len(relationTypes) == 0 {
		return nil, fmt.Errorf("extract: no relation types given")
	}
	opt = opt.norm()
	if err := g.initBatch(); err != nil {
		return nil, err
	}
	relIDs := make([][]int32, len(relationTypes))
	for i, r := range relationTypes {
		ids, err := g.Model.TokenizeRaw(r)
		if err != nil {
			return nil, fmt.Errorf("extract: tokenize relation type %q: %w", r, err)
		}
		relIDs[i] = ids
	}
	txts := make([]string, len(items))
	for i, it := range items {
		txts[i] = it.Text
	}
	if err := warmWords(g.wordIDs, txts, g.Model.TokenizeRaw); err != nil {
		// a word that fails to tokenise fails only its own text below (skipped), warm what can be warmed
		_ = err
	}
	out := make([][]Relation, len(items))
	var seqs []relSeq
	for i, it := range items {
		if len(it.Entities) < 2 {
			continue
		}
		ids, wm, words, err := g.buildRelationPromptCached(it.Text, relIDs)
		if err != nil {
			g.Skipped++
			continue
		}
		bad := false
		for _, e := range it.Entities {
			if e.Start < 0 || e.End >= len(words) || e.Start > e.End {
				bad = true
			}
		}
		if bad {
			return nil, fmt.Errorf("extract: entity span out of range for %d words", len(words))
		}
		seqs = append(seqs, relSeq{ids, wm, words, it.Entities, i})
	}
	// Sorted by entity count, then word count, then tokens, and a batch holds sequences of ONE entity count: the pair-score GEMM of a sequence is a
	// hipBLAS call whose result bits depend on its row count (the pairs of that sequence), so the head stage keeps exactly that shape (no pair padding).
	sort.SliceStable(seqs, func(a, b int) bool {
		if len(seqs[a].ents) != len(seqs[b].ents) {
			return len(seqs[a].ents) < len(seqs[b].ents)
		}
		if len(seqs[a].words) != len(seqs[b].words) {
			return len(seqs[a].words) < len(seqs[b].words)
		}
		return len(seqs[a].ids) < len(seqs[b].ids)
	})
	for i := 0; i < len(seqs); {
		j, tok := i, 0
		for j < len(seqs) && j-i < opt.MaxSeqs && (j == i || (len(seqs[j].ents) == len(seqs[i].ents) && tok+len(seqs[j].ids) <= opt.TokenBudget)) {
			tok += len(seqs[j].ids)
			j++
		}
		res, err := g.relBatch(seqs[i:j], relationTypes, threshold)
		if err != nil {
			return nil, err
		}
		for k := range res {
			out[seqs[i+k].itemIdx] = res[k]
		}
		i = j
	}
	return out, nil
}

// relBatch runs one packed batch: the encoder stage over the packed token axis, then the head stage over the strided word axis and
// the per-sequence padded entity (Ep) and ordered-pair (Ep*(Ep-1)) axes; see batch.go.
func (g *LoadedGlirel) relBatch(seqs []relSeq, relationTypes []string, threshold float32) ([][]Relation, error) {
	f := g.fast
	rt := f.rt
	B, R := len(seqs), len(relationTypes)
	gd := g.glirelHiddenDim
	var ids, relPos []int32
	seqLens := make([]int, B)
	seqOff := make([]int, B)
	maxWords, maxEnts, realWords, realPairs := 0, 0, 0, 0
	for k, s := range seqs {
		seqOff[k] = len(ids)
		realWords += len(s.words)
		maxWords = max(maxWords, len(s.words))
		maxEnts = max(maxEnts, len(s.ents))
		realPairs += len(s.ents) * (len(s.ents) - 1)
		seqLens[k] = len(s.ids)
		for t, id := range s.ids {
			ids = append(ids, id)
			if id == g.cfg.RelTokenIndex {
				relPos = append(relPos, intconv.To[int32](seqOff[k]+t))
			}
		}
	}
	if len(relPos) != B*R {
		return nil, fmt.Errorf("extract: fast path found %d <<REL>> positions for %d x %d relation types", len(relPos), B, R)
	}
	if err := rt.encode(f.enc, encProj{w: g.dProjW, b: g.dProjB, gd: gd}, ids, seqLens); err != nil {
		return nil, err
	}
	Bw, Wp, Ep := bucketUp(B, bucketSteps), bucketUp(maxWords, bucketSteps), maxEnts // one entity count per batch: Ep is exact
	W, Pp := Bw*Wp, Ep*(Ep-1)
	g.BatchStats.Tokens += len(ids)
	g.BatchStats.Words += realWords
	g.BatchStats.PaddedWords += W - realWords
	g.BatchStats.Seqs += B
	g.BatchStats.Batches++
	g.BatchStats.Pairs += realPairs
	g.BatchStats.PaddedPairs += Bw*Pp - realPairs

	// meta: relPos[Bw*R] | labPos[Bw*R] | wordPos[W] | wordStart[Bw] | wordLen[Bw] | sIdx[Bw*Ep] | eIdx[Bw*Ep] | hIdx[Bw*Pp] | tIdx[Bw*Pp]
	var lay i32Meta
	off := [9]int{lay.add(Bw * R), lay.add(Bw * R), lay.add(W), lay.add(Bw), lay.add(Bw), lay.add(Bw * Ep), lay.add(Bw * Ep), lay.add(Bw * Pp), lay.add(Bw * Pp)}
	meta := make([]int32, lay.n)
	for i, p := range relPos {
		meta[off[0]+i] = p
		meta[off[1]+i] = p + 1
	}
	for k, s := range seqs {
		for t, m := range s.wm {
			if m > 0 {
				meta[off[2]+k*Wp+int(m)-1] = intconv.To[int32](seqOff[k] + t)
			}
		}
		meta[off[4]+k] = intconv.To[int32](len(s.words))
		for i, e := range s.ents {
			meta[off[5]+k*Ep+i] = intconv.To[int32](k*Wp + e.Start)
			meta[off[6]+k*Ep+i] = intconv.To[int32](k*Wp + e.End)
		}
		pj, n := 0, len(s.ents)
		for i := 0; i < n; i++ { // ordered pairs i != j, in the standard path's order
			for j := 0; j < n; j++ {
				if i != j {
					meta[off[7]+k*Pp+pj] = intconv.To[int32](k*Ep + i)
					meta[off[8]+k*Pp+pj] = intconv.To[int32](k*Ep + j)
					pj++
				}
			}
		}
	}
	for k := 0; k < Bw; k++ {
		meta[off[3]+k] = intconv.To[int32](k * Wp)
	}
	c, err := rt.headProgram(headKey{kind: 1, b: Bw, w: Wp, n: R, e: Ep, thr: math.Float32bits(threshold)}, lay.n, func(b *bp, mb backend.DevicePtr, aux *stageAux) {
		g.recordRel(b, mb, aux, Bw, Wp, R, Ep, threshold, off)
	})
	if err != nil {
		return nil, err
	}
	if err := rt.launch(c, meta); err != nil {
		return nil, err
	}
	aux := c.Aux.(*stageAux)
	// the kept (pair, relation) entries come back in index order; entries of padded pair rows are dropped here
	cnt := make([]int32, 1)
	if err := backend.ReadSlice(rt.drv, c.Ptr(aux.res), cnt); err != nil {
		return nil, err
	}
	nSel := int(cnt[0])
	var selIdx []int32
	var selVal []float32
	if nSel > 0 {
		selIdx, selVal = make([]int32, nSel), make([]float32, nSel)
		if err := backend.ReadSlice(rt.drv, c.Ptr(aux.res2).Offset(0, int64(nSel)*4), selIdx); err != nil {
			return nil, err
		}
		if err := backend.ReadSlice(rt.drv, c.Ptr(aux.res3).Offset(0, int64(nSel)*4), selVal); err != nil {
			return nil, err
		}
	}
	out := make([][]Relation, B)
	for e := 0; e < nSel; e++ {
		i := int(selIdx[e])
		k, pj, cl := i/(Pp*R), (i%(Pp*R))/R, i%R
		if k >= B {
			continue
		}
		s := seqs[k]
		n := len(s.ents)
		if pj >= n*(n-1) {
			continue
		}
		hi, ti := pj/(n-1), pj%(n-1)
		if ti >= hi {
			ti++
		}
		out[k] = append(out[k], Relation{Source: s.ents[hi].Text, Relation: relationTypes[cl], Target: s.ents[ti].Text, Score: selVal[e], HeadIdx: hi, TailIdx: ti})
	}
	return out, nil
}

// recordRel records the head stage of GLiREL.
func (g *LoadedGlirel) recordRel(b *bp, meta backend.DevicePtr, aux *stageAux, Bw, Wp, R, Ep int, threshold float32, off [9]int) {
	f := g.fast
	rt := f.rt
	gd := g.glirelHiddenDim
	W, E, Pp := Bw*Wp, Bw*Ep, Ep*(Ep-1)
	P := Bw * Pp
	v := func(i, n int) backend.DevicePtr { return i32View(meta, off[i], n) }
	rels := b.gather(rt.tok, v(0, Bw*R), Bw*R, gd)
	labs := b.gather(rt.tok, v(1, Bw*R), Bw*R, gd)
	b.AddAndScale(rels, labs, rels, 0.5, Bw*R*gd)
	relT := b.mlp(g.promptRepMLP, rels, Bw*R)
	words := b.gather(rt.tok, v(2, W), W, gd)
	wl := b.lstm(f.lstm, words, W, Bw, v(3, Bw), v(4, Bw))
	sg := b.gather(wl, v(5, E), E, gd)
	eg := b.gather(wl, v(6, E), E, gd)
	sp := b.mlp(g.projectStart, sg, E)
	ep := b.mlp(g.projectEnd, eg, E)
	cat := b.f32(E * 2 * gd)
	b.Concat(sp, ep, cat, E, gd, gd)
	b.ReLU(cat, cat, E*2*gd)
	entReps := b.mlp(g.spanOut, cat, E)
	hr := b.gather(entReps, v(7, P), P, gd)
	tr := b.gather(entReps, v(8, P), P, gd)
	pcat := b.f32(P * 2 * gd)
	b.Concat(hr, tr, pcat, P, gd, gd)
	pairReps := b.mlp(g.pairOut, pcat, P)
	scores := b.f32(P * R)
	for k := 0; k < Bw; k++ { // every sequence has the same Pp pair rows (padded rows are dropped when the results are read)
		a := pairReps.Offset(int64(k*Pp*gd)*4, int64(Pp*gd)*4)
		p := relT.Offset(int64(k*R*gd)*4, int64(R*gd)*4)
		o := scores.Offset(int64(k*Pp*R)*4, int64(Pp*R)*4)
		b.MatMul(a, p, o, Pp, R, gd, false, true)
	}
	b.Sigmoid(scores, scores, P*R)
	aux.res = b.Input(4)
	aux.res2 = b.Input(int64(P*R) * 4)
	aux.res3 = b.Input(int64(P*R) * 4)
	b.Call("ThresholdCompact", scores, aux.res2, aux.res3, aux.res, P*R, threshold)
}

// ExtractRelationsForSpans is the batch-of-one case of ExtractRelationsMany.
func (g *LoadedGlirel) ExtractRelationsForSpans(text string, entities []EntityRef, relationTypes []string, threshold float32) ([]Relation, error) {
	out, err := g.ExtractRelationsMany([]RelInput{{Text: text, Entities: entities}}, relationTypes, threshold, BatchOptions{})
	if err != nil {
		return nil, err
	}
	return out[0], nil
}
