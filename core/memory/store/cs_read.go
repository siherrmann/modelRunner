package store

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/gpuer/storage/page"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// cs_read.go: the read side of the content engine. A csView is a Snapshot of the content: it pins the lsm runs (lease), the opened run files (reference
// counted) and the generation (resident tables + tail), and filters the append-only tail by the epoch it was taken at. Everything a reader walks in
// the tail is read under the state lock; the sealed runs and the base tables are immutable.

type csView struct {
	cs    *contentStore
	g     *gen
	epoch models.Epoch
	// the live counters at the view's epoch
	nLive, tokens int64
	snap          *lsm.Snapshot
	runs          []*runSet
	closed        bool
}

// acquire pins the current generation at the visible epoch.
func (cs *contentStore) acquire() (*csView, error) {
	if err := cs.err(); err != nil {
		return nil, err
	}
	// generation and lsm lease are taken under ONE read lock; the manifest edit that installs a generation happens under the write lock, so the lease
	// pins exactly the runs of the generation the view got
	cs.mu.RLock()
	g := cs.cur
	v := &csView{cs: cs, g: g, epoch: cs.epoch(), nLive: cs.nLive, tokens: cs.tokens}
	for _, r := range g.runs {
		v.runs = append(v.runs, r.retain())
	}
	snap, err := cs.ls.Acquire()
	cs.mu.RUnlock()
	if err != nil {
		v.releaseRuns()
		return nil, err
	}
	v.snap = snap
	return v, nil
}

func (v *csView) releaseRuns() {
	for _, r := range v.runs {
		r.release()
	}
	v.runs = nil
}

// release unpins the view. Reading after release is a bug. Idempotent.
func (v *csView) release() {
	if v == nil || v.closed {
		return
	}
	v.closed = true
	v.releaseRuns() // the run files are closed first, then the lsm pin goes (GC may delete obsolete runs)
	if v.snap != nil {
		v.snap.Release()
	}
}

// Err is nil while the lease of the view is valid; check it after a long read.
func (v *csView) leaseErr() error {
	if v.snap != nil {
		return v.snap.Err()
	}
	return nil
}

func (v *csView) lookup(id models.BlockID) (blockInfo, bool) {
	v.cs.mu.RLock()
	defer v.cs.mu.RUnlock()
	return v.g.lookup(id, v.epoch)
}

var pageBufs = sync.Pool{New: func() any { b := page.AlignedBuf(64 << 10); return &b }}

// pageCache remembers the last page a sequential scan read.
type pageCache struct {
	rs   *runSet
	page int
	buf  *[]byte
}

func (pc *pageCache) release() {
	if pc.buf != nil {
		pageBufs.Put(pc.buf)
		pc.buf = nil
	}
}

var errNoBlock = errors.New("store: no such block")

// tokensOf returns the tokens of a visible block.
func (v *csView) tokensOf(id models.BlockID, pc *pageCache) ([]int32, error) {
	cs := v.cs
	cs.mu.RLock()
	if t, ok := v.g.tx.info[id]; ok {
		vis := t.birth <= v.epoch
		if de, dead := v.g.tail.Dead(id); dead && de <= v.epoch {
			vis = false
		}
		toks := v.g.tx.toks[id]
		cs.mu.RUnlock()
		if !vis {
			return nil, errNoBlock
		}
		return append([]int32(nil), toks...), nil
	}
	_, ok := v.g.lookup(id, v.epoch)
	cs.mu.RUnlock()
	if !ok {
		return nil, errNoBlock
	}
	return v.runTokens(id, pc)
}

// runTokens reads the tokens of a block that lives in a sealed run.
func (v *csView) runTokens(id models.BlockID, pc *pageCache) ([]int32, error) {
	for i := len(v.g.runs) - 1; i >= 0; i-- {
		rs := v.g.runs[i]
		if rs.meta.MinBlock == 0 || uint64(id) < rs.meta.MinBlock {
			continue
		}
		pr, err := rs.pager(fBlocks)
		if err != nil {
			return nil, err
		}
		if pr == nil {
			continue
		}
		node := intconv.To[int32](uint64(id) - rs.meta.MinBlock)
		if int64(node) >= pr.Nodes {
			continue
		}
		p, err := pr.PageOf(node)
		if err != nil {
			return nil, err
		}
		if p < 0 {
			continue
		}
		var buf []byte
		if pc != nil && pc.rs == rs && pc.page == p && pc.buf != nil {
			buf = *pc.buf
		} else {
			var bp *[]byte
			if pc != nil {
				if pc.buf == nil {
					pc.buf = pageBufs.Get().(*[]byte)
				}
				bp = pc.buf
			} else {
				bp = pageBufs.Get().(*[]byte)
				defer pageBufs.Put(bp)
			}
			if err := pr.ReadPageChecked(p, *bp); err != nil {
				return nil, fmt.Errorf("store: run %d block %d: %w", rs.run.ID, id, err)
			}
			buf = *bp
			if pc != nil {
				pc.rs, pc.page = rs, p
			}
		}
		rec, ok := page.Record(buf, node)
		if !ok {
			continue
		}
		return decTokens(rec)
	}
	return nil, fmt.Errorf("store: block %d is listed but has no data in any run", id)
}

func decTokens(rec []byte) ([]int32, error) {
	d := newDec(rec)
	out := make([]int32, 0, 128)
	for !d.done() {
		out = append(out, d.tok())
	}
	return out, d.err
}

// postings returns the postings of term that are live at the view's epoch, in block id order.
func (v *csView) postings(term int32) (ids []models.BlockID, tfs []uint16, err error) {
	key := key32(intconv.Wrap[uint32](term))
	for _, rs := range v.g.runs {
		rr, e := rs.sorted(fPost)
		if e != nil {
			return nil, nil, e
		}
		if rr == nil {
			continue
		}
		val, ok, e := rr.Get(key)
		if e != nil {
			return nil, nil, e
		}
		if !ok {
			continue
		}
		v.cs.mu.RLock()
		e = eachPosting(val, func(id models.BlockID, tf uint16) {
			if _, live := v.g.lookup(id, v.epoch); live {
				ids = append(ids, id)
				tfs = append(tfs, tf)
			}
		})
		v.cs.mu.RUnlock()
		if e != nil {
			return nil, nil, e
		}
	}
	v.cs.mu.RLock()
	for _, p := range v.g.tail.lex[term] {
		if p.Epoch > v.epoch {
			break
		}
		if _, live := v.g.lookup(p.Block, v.epoch); live {
			ids = append(ids, p.Block)
			tfs = append(tfs, uint16(min(p.TF, math.MaxUint16)))
		}
	}
	v.cs.mu.RUnlock()
	return ids, tfs, nil
}

const (
	bm25K1 = 1.2
	bm25B  = 0.75
)

// LexIDFPower is the exponent of the idf weight of a query term in the BM25 stage. 1 = classic BM25 (default). 2 sharpens the stage on the
// question's rare words: on token-level (emergent) blocks it lifted the document-section top-1 from 0.33 to 0.84 and code "define"@8 from 0.53
// to 0.93, but on the model's BPE tokens the end-to-end code questions got worse (rt3+f3: 0.73 -> 0.53), so it stays a tuning knob.
var LexIDFPower = 1.0

// lexSearch scores the blocks with BM25 over the distinct query tokens. Tokens present in more than maxDF of the blocks are ignored (words every block has
// carry no information and would make the postings walk long).
func (v *csView) lexSearch(q []int32, k int, maxDF float64) []models.LexHit {
	n := float64(v.nLive)
	if n == 0 {
		return nil
	}
	avg := float64(v.tokens) / n
	seen := map[int32]bool{}
	acc := map[models.BlockID]float64{}
	for _, t := range q {
		if seen[t] {
			continue
		}
		seen[t] = true
		ids, tfs, err := v.postings(t)
		if err != nil {
			continue
		}
		df := float64(len(ids))
		if df == 0 || (n > 20 && df > maxDF*n) {
			continue
		}
		idf := math.Log(1 + (n-df+0.5)/(df+0.5))
		idf = math.Pow(idf, LexIDFPower)
		for i, id := range ids {
			bi, ok := v.lookup(id)
			if !ok {
				continue
			}
			tf := float64(tfs[i])
			dl := float64(bi.n)
			acc[id] += idf * tf * (bm25K1 + 1) / (tf + bm25K1*(1-bm25B+bm25B*dl/avg))
		}
	}
	hits := make([]models.LexHit, 0, len(acc))
	for id, s := range acc {
		hits = append(hits, models.LexHit{Ref: v.cs.ref(id), Score: s})
	}
	sort.Slice(hits, func(i, j int) bool {
		return hits[i].Score > hits[j].Score || hits[i].Score == hits[j].Score && hits[i].Ref < hits[j].Ref
	})
	if len(hits) > k {
		hits = hits[:k]
	}
	return hits
}

// docFreq is the number of live blocks that contain t, and the number of live blocks.
func (v *csView) docFreq(t int32) (df, n int) {
	ids, _, err := v.postings(t)
	if err != nil {
		return 0, int(v.nLive)
	}
	return len(ids), int(v.nLive)
}

// lexCoverage is the share of the query's evidence a BM25 score represents: score divided by the best score a block could reach (every distinct
// informative query token present with unbounded frequency).
func (v *csView) lexCoverage(q []int32, score float64) float64 {
	if score <= 0 {
		return 0
	}
	n := float64(v.nLive)
	seen := map[int32]bool{}
	var ideal float64
	for _, t := range q {
		if seen[t] {
			continue
		}
		seen[t] = true
		ids, _, err := v.postings(t)
		if err != nil {
			continue
		}
		df := float64(len(ids))
		if df == 0 || (n > 20 && df > 0.3*n) {
			continue
		}
		idf := math.Log(1 + (n-df+0.5)/(df+0.5))
		ideal += math.Pow(idf, LexIDFPower)
	}
	if ideal == 0 {
		return 0
	}
	return score / ideal
}

// liveIDs lists the visible block ids in ascending order.
func (v *csView) liveIDs() []models.BlockID {
	var out []models.BlockID
	hi := max(v.g.base.maxID, v.g.tx.nextID)
	v.cs.mu.RLock()
	hi = max(hi, v.cs.nextID)
	for id := models.BlockID(1); id < hi; id++ {
		if _, ok := v.g.lookup(id, v.epoch); ok {
			out = append(out, id)
		}
	}
	v.cs.mu.RUnlock()
	return out
}

// eachBlock visits every visible block in id order with its tokens.
func (v *csView) eachBlock(f func(id models.BlockID, toks []int32) error) error {
	var pc pageCache
	defer pc.release()
	for _, id := range v.liveIDs() {
		toks, err := v.tokensOf(id, &pc)
		if err != nil {
			return err
		}
		if err := f(id, toks); err != nil {
			return err
		}
	}
	return v.leaseErr()
}

// provScan calls f for every provenance record visible at the view's epoch, in write order (oldest first); f returns false to stop.
func (v *csView) provScan(f func(models.ProvRec) bool) error {
	for _, rs := range v.g.runs {
		stop := false
		err := rs.each(fProv, func(k, val []byte) error {
			if models.Epoch(unkey64(k)) > v.epoch {
				stop = true
				return errStopScan
			}
			r, err := decProvVal(val)
			if err != nil {
				return err
			}
			if !f(r) {
				stop = true
				return errStopScan
			}
			return nil
		})
		if err != nil && !errors.Is(err, errStopScan) {
			return err
		}
		if stop {
			return nil
		}
	}
	v.cs.mu.RLock()
	var tail []models.ProvRec
	for _, p := range v.g.tx.prov {
		if p.epoch > v.epoch {
			break
		}
		tail = append(tail, p.rec)
	}
	v.cs.mu.RUnlock()
	for _, r := range tail {
		if !f(r) {
			return nil
		}
	}
	return nil
}

var errStopScan = errors.New("stop")

// sourceBlocks lists the visible blocks that carry a reference of source (version < 0: any version), ascending.
func (v *csView) sourceBlocks(source string, version int64) []models.BlockID {
	sid := sourceID(source)
	seen := map[models.BlockID]bool{}
	var out []models.BlockID
	add := func(l []srcEntry) {
		for _, e := range l {
			if version >= 0 && int64(e.ver) != version {
				continue
			}
			id := models.BlockID(e.id)
			if seen[id] {
				continue
			}
			if _, ok := v.g.lookup(id, v.epoch); ok {
				seen[id] = true
				out = append(out, id)
			}
		}
	}
	v.cs.mu.RLock()
	add(v.g.base.bySrc[sid])
	add(v.g.tx.bySrc[sid])
	v.cs.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// seqDocFreq counts (up to limit) the live blocks in which the token sequence seq occurs contiguously (W14: does the store contain this WORD, not only its
// pieces). The blocks that hold all the pieces come from the postings (rarest piece first, the others intersect), the contiguity is checked on their tokens.
func (v *csView) seqDocFreq(seq []int32, limit int) int {
	if len(seq) == 0 || limit <= 0 {
		return 0
	}
	type plist struct {
		t   int32
		ids []models.BlockID
	}
	var pls []plist
	seen := map[int32]bool{}
	for _, t := range seq {
		if seen[t] {
			continue
		}
		seen[t] = true
		ids, _, err := v.postings(t)
		if err != nil || len(ids) == 0 {
			return 0 // a piece the store has never seen: the sequence is not in it
		}
		pls = append(pls, plist{t, ids})
	}
	sort.Slice(pls, func(i, j int) bool { return len(pls[i].ids) < len(pls[j].ids) })
	cand := pls[0].ids
	for _, p := range pls[1:] {
		in := make(map[models.BlockID]bool, len(p.ids))
		for _, id := range p.ids {
			in[id] = true
		}
		next := cand[:0:0]
		for _, id := range cand {
			if in[id] {
				next = append(next, id)
			}
		}
		cand = next
		if len(cand) == 0 {
			return 0
		}
	}
	if len(seq) == 1 {
		return min(len(cand), limit)
	}
	var pc pageCache
	defer pc.release()
	found := 0
	for _, id := range cand {
		toks, err := v.tokensOf(id, &pc)
		if err != nil {
			continue
		}
		if containsSeq(toks, seq) {
			if found++; found >= limit {
				break
			}
		}
	}
	return found
}

// containsSeq reports whether seq occurs contiguously in toks.
func containsSeq(toks, seq []int32) bool {
	for i := 0; i+len(seq) <= len(toks); i++ {
		if toks[i] != seq[0] {
			continue
		}
		j := 1
		for j < len(seq) && toks[i+j] == seq[j] {
			j++
		}
		if j == len(seq) {
			return true
		}
	}
	return false
}
