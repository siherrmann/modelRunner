package llm

import (
	"encoding/binary"
	"fmt"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// Qwen4's per-layer embedding (PLE) looks up hashed n-grams of the token stream in a table of some 160 million rows
// (about 20 GB of FP8, or of Q8_0 in the ternary GGUF). The lookup is the host's part: the table stays in the memory-mapped checkpoint and only the
// rows a token needs are read, dequantized and uploaded with the dispatch; the GPU does the rest (graphs/qwen4.go).
//
// For the token at position p, n-gram length n hashes the tokens at p, p-1, ..., p-n+1, each multiplied by its own
// odd multiplier and xor-ed together, modulo every head's prime vocabulary. A segment restarts after the EOS token and
// before the first token: a context position at or behind the last EOS (or before the sequence) reads as EOS.

// qwen4PLETable is the n-gram embedding of one PLE layer.
type qwen4PLETable struct {
	ngram, headsPerNgram, dim int
	eos                       int64
	mult                      []int64 // per context position 0..ngram-1
	vocab, offs               []int64 // per head
	shards                    [][]byte
	rowsPerShard              int
	scale                     float32
	typ                       uint32 // tensor type of the rows
	rowBytes                  int
}

// newQwen4PLETable reads the hash parameters and locates the table shards of PLE layer l.
func newQwen4PLETable(ex formats.LayerWeightExtractor, cfg formats.ModelConfig, l int) (*qwen4PLETable, error) {
	q := cfg.Qwen4
	heads := (q.NgramSize - 1) * q.HeadsPerNgram
	if heads <= 0 || q.PLEEmbedDim%heads != 0 {
		return nil, fmt.Errorf("qwen4: PLE layer %d: %d hash heads do not split the %d-wide embedding", l, heads, q.PLEEmbedDim)
	}
	t := &qwen4PLETable{ngram: q.NgramSize, headsPerNgram: q.HeadsPerNgram, dim: q.PLEEmbedDim / heads, eos: int64(q.EOS)}
	p := qwen4LayerName(l, "ple.ple_embedding.")
	var err error
	if t.mult, err = qwen4ReadInt64(ex, p+"layer_multipliers", q.NgramSize); err != nil {
		return nil, err
	}
	if t.vocab, err = qwen4ReadInt64(ex, p+"ngram_heads_vocab_sizes", heads); err != nil {
		return nil, err
	}
	if t.offs, err = qwen4ReadInt64(ex, p+"ngram_heads_offsets", heads); err != nil {
		return nil, err
	}
	for _, v := range t.vocab {
		if v <= 0 {
			return nil, fmt.Errorf("qwen4: PLE layer %d: a hash head has vocabulary %d", l, v)
		}
	}
	sc, err := qwen4Read(ex, p+"ngram_embedding.weight_scale", 1)
	if err != nil {
		return nil, err
	}
	t.scale = sc[0]
	total := 0
	for i := 0; ; i++ {
		s, ok := ex.GetTensorInfo(fmt.Sprintf("%sngram_embedding.shard_%d.weight", p, i))
		if !ok {
			break
		}
		if len(s.Dims) != 2 || intconv.To[int](s.Dims[1]) != t.dim || s.Dims[0] == 0 || len(s.Data) == 0 || len(s.Data)%intconv.To[int](s.Dims[0]) != 0 {
			return nil, fmt.Errorf("qwen4: PLE layer %d: shard %d is %v with %d bytes, want whole rows of %d", l, i, s.Dims, len(s.Data), t.dim)
		}
		if i == 0 {
			t.rowsPerShard, t.typ, t.rowBytes = intconv.To[int](s.Dims[0]), s.Type, len(s.Data)/intconv.To[int](s.Dims[0])
			if err := t.decode(s.Data[:t.rowBytes], make([]float32, t.dim)); err != nil {
				return nil, fmt.Errorf("qwen4: PLE layer %d: %w", l, err)
			}
		} else if s.Type != t.typ || len(s.Data)/intconv.To[int](s.Dims[0]) != t.rowBytes {
			return nil, fmt.Errorf("qwen4: PLE layer %d: shard %d has rows of type %d and %d bytes, shard 0 of type %d and %d", l, i, s.Type, len(s.Data)/intconv.To[int](s.Dims[0]), t.typ, t.rowBytes)
		} else if intconv.To[int](s.Dims[0]) != t.rowsPerShard {
			return nil, fmt.Errorf("qwen4: PLE layer %d: shard %d has %d rows, shard 0 has %d", l, i, s.Dims[0], t.rowsPerShard)
		}
		t.shards = append(t.shards, s.Data)
		total += intconv.To[int](s.Dims[0])
	}
	last := t.offs[heads-1] + t.vocab[heads-1]
	if len(t.shards) == 0 || int64(total) < last {
		return nil, fmt.Errorf("qwen4: PLE layer %d: the table has %d rows, the hash heads address %d", l, total, last)
	}
	return t, nil
}

// qwen4ReadInt64 reads an int64 tensor of n values.
func qwen4ReadInt64(ex formats.LayerWeightExtractor, name string, n int) ([]int64, error) {
	t, ok := ex.GetTensorInfo(name)
	if !ok {
		return nil, fmt.Errorf("qwen4: tensor %s is missing", name)
	}
	if t.Type != safetensors.TYPE_I_64 || len(t.Data) != 8*n {
		return nil, fmt.Errorf("qwen4: tensor %s is type %d with %d bytes, want %d int64 values", name, t.Type, len(t.Data), n)
	}
	out := make([]int64, n)
	for i := range out {
		out[i] = int64(binary.LittleEndian.Uint64(t.Data[8*i:]))
	}
	return out, nil
}

// ids returns the table rows of the token whose context is ctx: ctx[0] is the token itself, ctx[k] the token k
// positions back (already EOS where the segment rule says so). The heads of n-gram length 2 come first.
func (t *qwen4PLETable) ids(ctx []int64, dst []int64) {
	h := 0
	for n := 2; n <= t.ngram; n++ {
		mixed := ctx[0] * t.mult[0]
		for k := 1; k < n; k++ {
			mixed ^= ctx[k] * t.mult[k]
		}
		for j := 0; j < t.headsPerNgram; j++ {
			v := t.vocab[h]
			dst[h] = (mixed%v+v)%v + t.offs[h]
			h++
		}
	}
}

// embed writes the dequantized n-gram embedding of the token with context ctx into dst (heads*dim floats).
func (t *qwen4PLETable) embed(ctx []int64, dst []float32) error {
	ids := make([]int64, len(t.vocab))
	t.ids(ctx, ids)
	for h, id := range ids {
		shard, row := int(id)/t.rowsPerShard, int(id)%t.rowsPerShard
		if err := t.decode(t.shards[shard][row*t.rowBytes:(row+1)*t.rowBytes], dst[h*t.dim:(h+1)*t.dim]); err != nil {
			return err
		}
	}
	return nil
}

// decode dequantizes one table row.
func (t *qwen4PLETable) decode(src []byte, dst []float32) error {
	if t.typ == safetensors.TYPE_F_8_E_4_M_3 {
		if len(src) != len(dst) {
			return fmt.Errorf("a table row of %d FP8 values has %d bytes", len(dst), len(src))
		}
		for i, b := range src {
			dst[i] = safetensors.F8E4M3ToFloat32(b)
		}
	} else if err := formats.DequantizeTensor(formats.TensorInfo{Name: "table row", Type: t.typ, Data: src}, formats.Float32SliceToBytes(dst)); err != nil {
		return err
	}
	for i := range dst {
		dst[i] *= t.scale
	}
	return nil
}

// qwen4PLEHistory remembers, per sequence slot, the tokens of the last few positions a dispatch processed, so the
// next row of the slot finds its n-gram context. Entries are tagged with their position: a speculative round that
// is rolled back simply rewrites them when it is replayed.
type qwen4PLEHistory struct {
	eos  int64
	ring [][qwen4HistLen]qwen4HistEntry
}

// qwen4HistLen is the ring size per slot. It must exceed the longest n-gram context plus the widest verify tile: the rejected guesses of a round
// are recorded too, and must not push out what the replay of its first token looks back at.
const qwen4HistLen = 64

// qwen4HistEntry is one remembered (position, token) pair; valid is false for an empty entry.
type qwen4HistEntry struct {
	pos   int32
	tok   int64
	valid bool
}

// newQwen4PLEHistory makes an empty history for slots sequences.
func newQwen4PLEHistory(slots int, eos uint32) *qwen4PLEHistory {
	return &qwen4PLEHistory{eos: int64(eos), ring: make([][qwen4HistLen]qwen4HistEntry, slots)}
}

// record notes that slot's token at pos is tok.
func (h *qwen4PLEHistory) record(slot int, pos int32, tok int64) {
	h.ring[slot][int(pos)%qwen4HistLen] = qwen4HistEntry{pos: pos, tok: tok, valid: true}
}

// reset forgets slot's history (a new sequence enters it).
func (h *qwen4PLEHistory) reset(slot int) { h.ring[slot] = [qwen4HistLen]qwen4HistEntry{} }

// swap exchanges the histories of two slots (the batch is compacted).
func (h *qwen4PLEHistory) swap(a, b int) { h.ring[a], h.ring[b] = h.ring[b], h.ring[a] }

// context fills ctx for slot's token tok at pos: ctx[0] = tok, ctx[k] = the token k positions back, or EOS where the
// segment rule (an EOS in between, or the start of the sequence) cuts it off.
func (h *qwen4PLEHistory) context(slot int, pos int32, tok int64, ctx []int64) error {
	ctx[0] = tok
	cut := false
	for k := 1; k < len(ctx); k++ {
		p := pos - int32(k)
		if cut || p < 0 {
			ctx[k], cut = h.eos, true
			continue
		}
		e := h.ring[slot][int(p)%qwen4HistLen]
		if !e.valid || e.pos != p {
			return fmt.Errorf("qwen4: PLE context of slot %d at position %d: position %d was never processed", slot, pos, p)
		}
		ctx[k] = e.tok
		if e.tok == h.eos {
			cut = true
		}
	}
	return nil
}

// qwen4PLE is the host side of every PLE layer of a Qwen4 model for one generation call: the tables and the token
// history of each sequence slot.
type qwen4PLE struct {
	tables []*qwen4PLETable // in the order of graphs.Qwen4Config.PLELayers
	hist   *qwen4PLEHistory
	ctx    []int64
	buf    []float32
}

// newQwen4PLE starts the PLE host side of a call over slots sequence slots.
func newQwen4PLE(tables []*qwen4PLETable, slots int, eos uint32) *qwen4PLE {
	n := 0
	if len(tables) > 0 {
		n = tables[0].ngram
	}
	return &qwen4PLE{tables: tables, hist: newQwen4PLEHistory(slots, eos), ctx: make([]int64, n)}
}

// seed records the tokens of slot before position upto that a dispatch never processes in this call (a prefix the
// prefix cache restored), so the first processed position finds its context.
func (p *qwen4PLE) seed(slot int, toks []int32, upto int) {
	for q := max(0, upto-qwen4HistLen); q < upto && q < len(toks); q++ {
		p.hist.record(slot, intconv.To[int32](q), int64(toks[q]))
	}
}

// rows computes the n-gram embeddings of a dispatch whose row i is position rowPos[i] (negative: padding, left
// zero) of token rowTok[i] in slot lo+i/perSeq, every PLE layer's rows after the previous layer's. The returned slice
// is reused by the next call. Each row is recorded and its context read before the next row: a prefill tile holds
// more positions of one slot than the history ring, so recording the whole tile first would overwrite the context
// of its first rows.
func (p *qwen4PLE) rows(lo, perSeq int, rowPos, rowTok []int32) ([]float32, error) {
	n := len(rowPos)
	var dim int
	if len(p.tables) > 0 {
		dim = len(p.tables[0].vocab) * p.tables[0].dim
	}
	if need := len(p.tables) * n * dim; cap(p.buf) < need {
		p.buf = make([]float32, need)
	} else {
		p.buf = p.buf[:need]
	}
	clear(p.buf)
	for i, pos := range rowPos {
		if pos < 0 {
			continue
		}
		slot := lo + i/perSeq
		p.hist.record(slot, pos, int64(rowTok[i]))
		if err := p.hist.context(slot, pos, int64(rowTok[i]), p.ctx); err != nil {
			return nil, err
		}
		for ti, t := range p.tables {
			if err := t.embed(p.ctx, p.buf[(ti*n+i)*dim:(ti*n+i+1)*dim]); err != nil {
				return nil, fmt.Errorf("qwen4: n-gram embedding: %w", err)
			}
		}
	}
	return p.buf, nil
}
