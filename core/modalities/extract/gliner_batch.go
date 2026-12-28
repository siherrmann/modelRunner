package extract

import (
	"fmt"
	"math"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// BatchOptions tune the batched path. Zero values mean the defaults.
type BatchOptions struct {
	TokenBudget int // packed tokens per batch (default 8192: scratch of about 1.7 GB for gliner-x-base; 4096 needed 1050 head-stage batches for 8300 atoms, 16384 gains 6 % more for 2.6 GB)
	MaxSeqs     int // sequences per batch (default 256)
	// WordSpread is how far the word counts of one GLiNER batch may differ, as a fraction of the shortest sequence's (default 0.125; negative: exactly one word count per
	// batch). The BiLSTM of the head stage runs as many steps as the longest sequence of the batch and fills the device only with many sequences, so a batch per word count
	// left it almost idle (1050 batches for 8300 atoms, 60 % of the entity time); the score GEMM keeps the row count of its own sequence whatever the spread, so for gliner-x-base the results are bit-identical (TestGlinerWordSpreadBitIdentical).
	WordSpread float64
}

func (o BatchOptions) norm() BatchOptions {
	if o.TokenBudget <= 0 {
		o.TokenBudget = 8192
	}
	if o.MaxSeqs <= 0 {
		o.MaxSeqs = 256
	}
	if o.WordSpread == 0 {
		o.WordSpread = 0.125
	}
	return o
}

type batchGliner struct {
	rt       *batchRT
	enc      packedEncoder
	lstm     *batchLSTM
	w1a, w1b backend.DevicePtr // out_project first layer split over the concat: [mid, gd] each
}

func (g *LoadedGliner) initBatch() error {
	if g.fast != nil {
		return nil
	}
	rt, err := newBatchRT(g.bb.ctx(), g.bb.engine())
	if err != nil {
		return err
	}
	rt.stats = &g.BatchStats
	enc, err := g.bb.newEncoder(rt)
	if err != nil {
		return err
	}
	ls, err := rt.newBatchLSTM(g.lstmFwd, g.lstmBwd)
	if err != nil {
		return err
	}
	p := g.spanRep.OutProject
	gd := g.glinerHiddenDim
	w1a, err := rt.alloc(int64(p.MidDim*gd) * 4)
	if err != nil {
		return err
	}
	w1b, err := rt.alloc(int64(p.MidDim*gd) * 4)
	if err != nil {
		return err
	}
	if err := rt.once(func(b *bp) error {
		b.Slice(p.dW1, w1a, p.MidDim, 2*gd, 0, gd)
		b.Slice(p.dW1, w1b, p.MidDim, 2*gd, gd, gd)
		return nil
	}); err != nil {
		return err
	}
	g.fast = &batchGliner{rt: rt, enc: enc, lstm: ls, w1a: w1a, w1b: w1b}
	g.wordIDs = map[string][]int32{}
	return nil
}

func (g *LoadedGliner) closeBatch() {
	if g.fast == nil {
		return
	}
	g.fast.rt.close() // programs first: they point at the buffers freed below
	g.fast.enc.close()
	g.fast.lstm.close(g.bb.driver())
	_ = g.bb.driver().Free(g.fast.w1a)
	_ = g.bb.driver().Free(g.fast.w1b)
	g.fast = nil
}

// tokenizeWord memoises Model.TokenizeRaw (words repeat heavily across a corpus).
func (g *LoadedGliner) tokenizeWord(w string) ([]int32, error) {
	if ids, ok := g.wordIDs[w]; ok {
		return ids, nil
	}
	ids, err := g.bb.tokenizeRaw(w)
	if err != nil {
		return nil, err
	}
	g.wordIDs[w] = ids
	return ids, nil
}

// buildPromptCached is buildPrompt with memoised word tokenisation (identical output).
func (g *LoadedGliner) buildPromptCached(text string, labelIDs [][]int32) (tokenIDs, wordsMask []int32, words []string, err error) {
	if cls := g.bb.clsID(); cls >= 0 { // T5 style backbones have no leading class token
		tokenIDs = append(tokenIDs, cls)
		wordsMask = append(wordsMask, 0)
	}
	for _, ids := range labelIDs {
		tokenIDs = append(tokenIDs, g.cfg.ClassTokenIndex)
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
	tokenIDs = append(tokenIDs, g.bb.sepID())
	wordsMask = append(wordsMask, 0)
	return tokenIDs, wordsMask, words, nil
}

type nerSeq struct {
	ids, wm []int32
	words   []string
}

// ExtractEntitiesMany is ExtractEntities for many texts at once: texts are deduplicated, sorted by length and run in padding-free
// packed batches (one sync per batch). The result is index-aligned with texts. A text without words yields no entities.
func (g *LoadedGliner) ExtractEntitiesMany(texts []string, labels []string, threshold float32, opt BatchOptions) ([][]EntitySpan, [][]string, error) {
	if len(labels) == 0 {
		return nil, nil, fmt.Errorf("extract: no labels given")
	}
	opt = opt.norm()
	if err := g.initBatch(); err != nil {
		return nil, nil, err
	}
	labelIDs := make([][]int32, len(labels))
	for i, l := range labels {
		ids, err := g.bb.tokenizeRaw(l)
		if err != nil {
			return nil, nil, fmt.Errorf("extract: tokenize label %q: %w", l, err)
		}
		labelIDs[i] = ids
	}
	uniq := map[string]int{}
	var order []string
	idxOf := make([]int, len(texts))
	for i, t := range texts {
		u, ok := uniq[t]
		if !ok {
			u = len(order)
			uniq[t] = u
			order = append(order, t)
		}
		idxOf[i] = u
	}
	if err := warmWords(g.wordIDs, order, g.bb.tokenizeRaw); err != nil {
		return nil, nil, err
	}
	seqs := make([]nerSeq, len(order))
	for u, t := range order {
		ids, wm, words, err := g.buildPromptCached(t, labelIDs)
		if err != nil { // e.g. a word the tokenizer maps to nothing (a BOM): the standard path fails the text, the fast path skips it
			g.Skipped++
			continue
		}
		seqs[u] = nerSeq{ids, wm, words}
	}
	byLen := make([]int, 0, len(order))
	for u := range seqs {
		if len(seqs[u].words) > 0 {
			byLen = append(byLen, u)
		}
	}
	// Sorted by word count (then token count). A batch holds sequences whose word counts lie within opt.WordSpread of the shortest one's (spread < 0: exactly one word count).
	// The score GEMM of a sequence is a hipBLAS call whose algorithm (and so the last bit of its result) depends on its row count n_k*MW, so the head stage gives
	// every sequence exactly that shape whatever its batch (nerBatch / recordNER): no word padding reaches a result. The packed encoder stage has no padding either way.
	sort.SliceStable(byLen, func(a, b int) bool {
		sa, sb := seqs[byLen[a]], seqs[byLen[b]]
		if len(sa.words) != len(sb.words) {
			return len(sa.words) < len(sb.words)
		}
		return len(sa.ids) < len(sb.ids)
	})
	ents := make([][]EntitySpan, len(order))
	for i := 0; i < len(byLen); {
		maxWords := len(seqs[byLen[i]].words)
		if opt.WordSpread > 0 {
			maxWords += int(float64(maxWords) * opt.WordSpread)
		}
		j, tok := i, 0
		for j < len(byLen) && j-i < opt.MaxSeqs && (j == i || (len(seqs[byLen[j]].words) <= maxWords && tok+len(seqs[byLen[j]].ids) <= opt.TokenBudget)) {
			tok += len(seqs[byLen[j]].ids)
			j++
		}
		batch := byLen[i:j]
		res, err := g.nerBatch(seqs, batch, labels, threshold)
		if err != nil {
			return nil, nil, err
		}
		for k, u := range batch {
			ents[u] = res[k]
		}
		i = j
	}
	outE := make([][]EntitySpan, len(texts))
	outW := make([][]string, len(texts))
	for i := range texts {
		outE[i] = ents[idxOf[i]]
		outW[i] = seqs[idxOf[i]].words
	}
	return outE, outW, nil
}

// nerBatch runs one packed batch (seqs[batch[k]]), shortest first: the encoder stage over the packed token axis, then the head stage
// over the strided word axis (sequence k owns the words [k*Wp, k*Wp+len_k)); see batch.go.
func (g *LoadedGliner) nerBatch(seqs []nerSeq, batch []int, labels []string, threshold float32) ([][]EntitySpan, error) {
	f := g.fast
	rt := f.rt
	B, L, MW := len(batch), len(labels), g.spanRep.MaxWidth
	gd := g.glinerHiddenDim
	var ids, classPos []int32
	seqLens := make([]int, B)
	seqOff := make([]int, B)
	wordOff := make([]int, B+1)
	maxWords := 0
	for k, u := range batch {
		s := seqs[u]
		seqOff[k] = len(ids)
		wordOff[k+1] = wordOff[k] + len(s.words)
		maxWords = max(maxWords, len(s.words))
		seqLens[k] = len(s.ids)
		for t, id := range s.ids {
			ids = append(ids, id)
			if id == g.cfg.ClassTokenIndex {
				classPos = append(classPos, intconv.To[int32](seqOff[k]+t))
			}
		}
	}
	if len(classPos) != B*L {
		return nil, fmt.Errorf("extract: fast path found %d <<ENT>> positions for %d x %d labels", len(classPos), B, L)
	}
	if err := rt.encode(f.enc, encProj{w: g.dProjW, b: g.dProjB, gd: gd}, ids, seqLens); err != nil {
		return nil, err
	}
	Bw, Wp := bucketUp(B, bucketSteps), maxWords // Wp: the longest sequence of the batch; sequence k owns the words [k*Wp, k*Wp+len_k)
	// ns: the word count of every sequence when the batch is not uniform (the program scores each sequence with its own row count, so its key lists them); nil: all have Wp words
	// and the program scores every one of the Bw padded sequences alike
	var ns []int
	nsKey := ""
	for k := 0; k < B; k++ {
		if wordOff[k+1]-wordOff[k] != Wp {
			ns = make([]int, B)
			for k2 := range ns {
				ns[k2] = wordOff[k2+1] - wordOff[k2]
			}
			nsKey = fmt.Sprint(ns)
			break
		}
	}
	W := Bw * Wp
	g.BatchStats.Tokens += len(ids)
	g.BatchStats.Words += wordOff[B]
	g.BatchStats.PaddedWords += W - wordOff[B]
	g.BatchStats.Seqs += B
	g.BatchStats.Batches++

	// meta: classPos[Bw*L] | wordPos[Bw*Wp] | wordStart[Bw] | wordLen[Bw] | wordEnd[W]
	var lay i32Meta
	oClass, oWord, oStart, oLen, oEnd := lay.add(Bw*L), lay.add(W), lay.add(Bw), lay.add(Bw), lay.add(W)
	meta := make([]int32, lay.n)
	copy(meta[oClass:], classPos)
	for k, u := range batch {
		nw := len(seqs[u].words)
		for t, m := range seqs[u].wm {
			if m > 0 {
				meta[oWord+k*Wp+int(m)-1] = intconv.To[int32](seqOff[k] + t)
			}
		}
		meta[oLen+k] = intconv.To[int32](nw)
		for w := 0; w < nw; w++ {
			meta[oEnd+k*Wp+w] = intconv.To[int32](k*Wp + nw)
		}
	}
	for k := 0; k < Bw; k++ {
		meta[oStart+k] = intconv.To[int32](k * Wp)
	}
	c, err := rt.headProgram(headKey{kind: 0, b: Bw, w: Wp, n: L, thr: math.Float32bits(threshold), ns: nsKey}, lay.n, func(b *bp, mb backend.DevicePtr, aux *stageAux) {
		g.recordNER(b, mb, aux, Bw, Wp, L, threshold, [5]int{oClass, oWord, oStart, oLen, oEnd}, ns)
	})
	if err != nil {
		return nil, err
	}
	if err := rt.launch(c, meta); err != nil {
		return nil, err
	}
	aux := c.Aux.(*stageAux)
	out := make([]int32, 3*W)
	if err := backend.ReadSlice(rt.drv, c.Ptr(aux.res), out); err != nil {
		return nil, err
	}
	if g.probHook != nil { // the tests compare the raw span probabilities with the reference; nil in production
		probs, err := downloadFloat32(rt.drv, c.Ptr(aux.scores), W*MW*L)
		if err != nil {
			return nil, err
		}
		for k := 0; k < B; k++ {
			nw := wordOff[k+1] - wordOff[k]
			g.probHook(batch[k], probs[k*Wp*MW*L:(k*Wp+nw)*MW*L], nw)
		}
	}
	res := make([][]EntitySpan, B)
	for k := 0; k < B; k++ {
		for w := 0; w < wordOff[k+1]-wordOff[k]; w++ {
			gw := k*Wp + w
			if c := out[2*gw]; c >= 0 {
				res[k] = append(res[k], EntitySpan{Start: w, End: w + int(out[2*gw+1]), Label: labels[c], Score: math.Float32frombits(intconv.Wrap[uint32](out[2*W+gw]))})
			}
		}
	}
	return res, nil
}

// recordNER records the head stage of GLiNER for Bw sequences of at most Wp words and L labels: prompt and word gathers from the token
// buffer, LSTM, span representations, per-sequence scores, sigmoid and the SpanNMS decode (only the kept spans are results).
func (g *LoadedGliner) recordNER(b *bp, meta backend.DevicePtr, aux *stageAux, Bw, Wp, L int, threshold float32, off [5]int, ns []int) {
	f := g.fast
	rt := f.rt
	gd, MW := g.glinerHiddenDim, g.spanRep.MaxWidth
	W := Bw * Wp
	classPos, wordPos := i32View(meta, off[0], Bw*L), i32View(meta, off[1], W)
	wordStart, wordLen, wordEnd := i32View(meta, off[2], Bw), i32View(meta, off[3], Bw), i32View(meta, off[4], W)
	prompts := b.gather(rt.tok, classPos, Bw*L, gd)
	promptsT := b.mlp(g.promptRepMLP, prompts, Bw*L)
	words := b.gather(rt.tok, wordPos, W, gd)
	wl := b.lstm(f.lstm, words, W, Bw, wordStart, wordLen)
	startReps := b.mlp(g.spanRep.ProjectStart, wl, W)
	endReps := b.mlp(g.spanRep.ProjectEnd, wl, W)
	// relu(cat(S,E)) W1^T + b1 = relu(S) W1a^T + relu(E) W1b^T + b1: the two halves are GEMMs over the W words, the per-span hidden
	// is a gather-add (exact factorisation, 12x fewer rows through the 1024 -> 2048 layer).
	b.ReLU(startReps, startReps, W*gd)
	b.ReLU(endReps, endReps, W*gd)
	op := g.spanRep.OutProject
	hA, hB := b.f32(W*op.MidDim), b.f32(W*op.MidDim)
	b.gemm(startReps, f.w1a, hA, W, gd, op.MidDim)
	b.gemm(endReps, f.w1b, hB, W, gd, op.MidDim)
	nSpans := W * MW
	hid := b.f32(nSpans * op.MidDim)
	b.Call("SpanHiddenPacked", hA, hB, op.dB1, hid, wordEnd, W, MW, op.MidDim)
	spanRep := b.f32(nSpans * op.OutDim)
	b.linear(hid, op.dW2, op.dB2, spanRep, nSpans, op.MidDim, op.OutDim)
	aux.scores = b.Input(int64(nSpans*L) * 4)
	nScored := Bw // uniform batch: every sequence, padded ones included, has the same Wp*MW span rows (padding rows are never decoded)
	if ns != nil {
		nScored = len(ns)
	}
	for k := 0; k < nScored; k++ { // else sequence k scores exactly its own ns[k]*MW rows (the rows behind them are never read), the shape its result bits were always computed with
		n := Wp * MW
		if ns != nil {
			n = ns[k] * MW
		}
		a := spanRep.Offset(int64(k*Wp*MW*gd)*4, int64(n*gd)*4)
		p := promptsT.Offset(int64(k*L*gd)*4, int64(L*gd)*4)
		o := aux.scores.Offset(int64(k*Wp*MW*L)*4, int64(n*L)*4)
		b.MatMul(a, p, o, n, L, gd, false, true)
	}
	b.Sigmoid(aux.scores, aux.scores, nSpans*L)
	work := b.Scratch(int64(W*MW) * 2 * 4)
	aux.res = b.Input(int64(3*W) * 4) // sel [2W] int32 | score [W] float32
	b.Call("SpanNMS", aux.scores, wordStart, wordLen, work, aux.res.Offset(0, int64(2*W)*4), aux.res.Offset(int64(2*W)*4, int64(W)*4), Bw, W, MW, L, threshold)
}

// ExtractEntities is the batch-of-one case of ExtractEntitiesMany.
func (g *LoadedGliner) ExtractEntities(text string, labels []string, threshold float32) ([]EntitySpan, []string, error) {
	ents, words, err := g.ExtractEntitiesMany([]string{text}, labels, threshold, BatchOptions{})
	if err != nil {
		return nil, nil, err
	}
	if len(words[0]) == 0 {
		return nil, nil, fmt.Errorf("extract: no words in input text")
	}
	return ents[0], words[0], nil
}

// EntitySpan is one decoded prediction: a word-index range [Start, End] (both inclusive, 0-indexed among the input's
// whitespace-split words) and its predicted label.
type EntitySpan struct {
	Start, End int
	Label      string
	Score      float32
}
