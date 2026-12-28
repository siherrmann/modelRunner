package llm

import (
	"errors"
	"fmt"
	"os"
	goruntime "runtime"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// expertSource is a checkpoint seen as routed experts. Whatever tensors it keeps them in, every expert consists of the same parts, and the store
// copies or converts those into its units. A source is read while the store is filled and, for cold experts, as long as the store lives.
type expertSource interface {
	// layout describes the experts of a layer as the checkpoint stores them.
	layout(layer int) (expertLayout, error)
	// batch returns a part of the experts from first on, back to back: at most limit of them, and as many as the source reads best at once. The
	// result may lie in bounce and is valid until bounce is used again.
	batch(layer, part, first, limit int, bounce *[]byte) ([]byte, error)
	// load writes a part of one expert to dst. Calls at the same time pass different workers.
	load(worker, layer, part, expert int, dst []byte) error
	// position orders layers by where they lie on the disk.
	position(layer int) int64
	// close ends the reading. Idempotent.
	close()
}

// expertPart is what a checkpoint stores in one piece per expert: the matrices first..first+count-1 of gate, up and down, all of type typ.
type expertPart struct {
	first, count int
	typ          uint32 // tensor type
	size         int64  // bytes per expert
}

// expertLayout is the shape of one layer's experts in the checkpoint.
type expertLayout struct {
	parts      []expertPart
	hidden, ff int // values of a row of gate and up, and of down
	gateless   bool
}

// typeOf is the tensor type of matrix m (gate, up, down).
func (y expertLayout) typeOf(m int) uint32 {
	for _, p := range y.parts {
		if m >= p.first && m < p.first+p.count {
			return p.typ
		}
	}
	return 0
}

// values is how many weights a part holds per expert.
func (y expertLayout) values(p expertPart) int {
	if y.gateless && p.first == 0 {
		return y.hidden * y.ff // the two matrices are the halves of up
	}
	return p.count * y.hidden * y.ff
}

// expertReaders is how many experts are read at the same time.
const expertReaders = 16

// newExpertSource finds out how the checkpoint behind ex stores its experts.
func newExpertSource(ex formats.LayerWeightExtractor, cfg formats.ModelConfig) (expertSource, error) {
	if units, ok := ex.(tierUnits); ok && units.Tiered() {
		return &tierSource{units: units, experts: int(cfg.RoutedExperts), hidden: int(cfg.EmbeddingDim), ff: int(cfg.RoutedExpertFF)}, nil
	}
	if _, stacked := ex.GetTensorInfo("blk.0.ffn_down_exps.weight"); cfg.Qwen4 != nil && !stacked {
		return &tensorSource{ex: ex, name: qwen4ExpertName, experts: int(cfg.RoutedExperts), hidden: int(cfg.EmbeddingDim), ff: int(cfg.RoutedExpertFF)}, nil
	}
	return newStackSource(ex, int(cfg.BlockCount), int(cfg.RoutedExperts), cfg.NemoChonk != nil)
}

// expertStack is a tensor with a part of every expert of a layer, expert after expert.
type expertStack struct {
	name string
	info formats.TensorInfo
	expertPart
}

// stackSource reads experts that are stacked in a few tensors per layer, "blk.N.ffn_*_exps.weight": gate, up and down on their own, gate and up of an
// expert as one matrix (Inkling 2), or, for a model without gates, only up and down.
type stackSource struct {
	experts  int
	gateless bool
	stacks   [][]expertStack // per layer, nil without experts
	reader   *gguf.Reader    // nil = the tensors are in memory
	direct   *directFile     // for batch: past the page cache
	files    []*os.File      // for load: through the page cache. Windows runs the reads of one handle one after another, so there are several
}

// expertBatch is how many experts a stackSource reads at once from a file.
const expertBatch = 8

// newStackSource finds the stacks of every layer. A model of gated experts has to say so (gateless false): without its gate tensor the shapes of a
// damaged checkpoint would pass for those of a gateless one.
func newStackSource(ex formats.LayerWeightExtractor, layers, experts int, gateless bool) (*stackSource, error) {
	c := &stackSource{experts: experts, gateless: gateless, stacks: make([][]expertStack, layers)}
	for l := range c.stacks {
		c.stacks[l] = expertStacks(ex, l, experts, gateless)
	}
	gx, ok := ex.(interface{ Reader() *gguf.Reader })
	if !ok || gx.Reader().Path() == "" {
		return c, nil
	}
	c.reader = gx.Reader()
	var err error
	if c.direct, err = openDirectReader(c.reader.Path()); err != nil {
		return nil, fmt.Errorf("expert source: %w", err)
	}
	for range min(expertReaders, goruntime.NumCPU()) {
		f, err := os.Open(c.reader.Path())
		if err != nil {
			c.close()
			return nil, fmt.Errorf("expert source: %w", err)
		}
		c.files = append(c.files, f)
	}
	return c, nil
}

// expertStacks finds the stacks of layer l, nil if one is missing.
func expertStacks(ex formats.LayerWeightExtractor, l, experts int, gateless bool) (stacks []expertStack) {
	add := func(role string, first, count int) bool {
		name := fmt.Sprintf("blk.%d.%s.weight", l, role)
		info, found := ex.GetTensorInfo(name)
		_, err := formats.CheckShape(info.Dims)
		size, fits := intconv.Try[int64](info.SizeInBytes)
		if found = found && len(info.Dims) == 3 && err == nil && fits; found {
			stacks = append(stacks, expertStack{name, info, expertPart{first, count, info.Type, size / int64(max(1, experts))}})
		}
		return found
	}
	switch {
	case gateless:
		if add("ffn_up_exps", 0, 2) && add("ffn_down_exps", 2, 1) {
			return stacks
		}
	case add("ffn_gate_up_exps", 0, 2):
		if add("ffn_down_exps", 2, 1) {
			return stacks
		}
	case add("ffn_gate_exps", 0, 1) && add("ffn_up_exps", 1, 1) && add("ffn_down_exps", 2, 1):
		return stacks
	}
	return nil
}

func (c *stackSource) layout(l int) (expertLayout, error) {
	stacks := c.stacks[l]
	if stacks == nil {
		return expertLayout{}, errors.New("routed expert tensors (ffn_{gate,up,down}_exps.weight or ffn_{gate_up,down}_exps.weight) are missing")
	}
	first, down := stacks[0], stacks[len(stacks)-1]
	y := expertLayout{hidden: intconv.To[int](first.info.Dims[0]), ff: intconv.To[int](down.info.Dims[0]), gateless: c.gateless}
	rows := y.ff * first.count // of the first stack
	if c.gateless {
		rows = y.ff
	}
	for _, s := range stacks {
		y.parts = append(y.parts, s.expertPart)
		want := [3]int{y.hidden, rows, c.experts}
		if s.first == 2 {
			want = [3]int{y.ff, y.hidden, c.experts}
		}
		if got := [3]int{intconv.To[int](s.info.Dims[0]), intconv.To[int](s.info.Dims[1]), intconv.To[int](s.info.Dims[2])}; got != want || (s.first < 2 && s.typ != first.typ) {
			return expertLayout{}, fmt.Errorf("expert tensors do not fit together: %s is %v of type %d, want %v", s.name, got, s.typ, want)
		}
		if n := intconv.To[int64](s.info.SizeInBytes); n != s.size*int64(c.experts) || (c.reader == nil && int64(len(s.info.Data)) != n) {
			return expertLayout{}, fmt.Errorf("%s has %d bytes (%d in memory), which are not %d experts", s.name, n, len(s.info.Data), c.experts)
		}
	}
	return y, nil
}

func (c *stackSource) batch(l, part, first, limit int, bounce *[]byte) ([]byte, error) {
	s := c.stacks[l][part]
	off := int64(first) * s.size
	if c.reader == nil {
		return s.info.Data[off:][:int64(limit)*s.size], nil
	}
	n := int64(min(limit, expertBatch)) * s.size
	if base, ok := c.reader.TensorFileOffset(s.name); ok {
		return c.direct.readView(base+off, n, bounce)
	}
	buf := grow(bounce, n)
	_, err := c.reader.ReadTensorAt(s.name, off, buf)
	return buf, err
}

func (c *stackSource) load(worker, l, part, expert int, dst []byte) error {
	s := c.stacks[l][part]
	off := int64(expert) * s.size
	if c.reader == nil {
		copy(dst, s.info.Data[off:][:s.size])
		return nil
	}
	if base, ok := c.reader.TensorFileOffset(s.name); ok {
		_, err := c.files[worker%len(c.files)].ReadAt(dst, base+off)
		return err
	}
	_, err := c.reader.ReadTensorAt(s.name, off, dst) // another file of a split checkpoint
	return err
}

func (c *stackSource) position(l int) int64 {
	if c.reader == nil {
		return int64(l)
	}
	off, _ := c.reader.TensorFileOffset(c.stacks[l][0].name)
	return off
}

func (c *stackSource) close() {
	for _, f := range c.files {
		_ = f.Close()
	}
	if c.direct != nil {
		_ = c.direct.Close()
	}
	c.files, c.direct = nil, nil
}

// tensorSource reads experts whose matrices are tensors of their own, as Hugging Face checkpoints store them. The weights are FP8 with block
// scales (formats.TYPE_FP_8_B, without a loss), bfloat16, or anything else as fp32.
type tensorSource struct {
	ex                  formats.LayerWeightExtractor
	name                func(layer, expert int, projection string) string
	experts, hidden, ff int
}

// expertProjections are gate, up and down as Hugging Face names them.
var expertProjections = [3]string{"gate_proj", "up_proj", "down_proj"}

// qwen4ExpertName is the checkpoint name of one projection of routed expert e of layer l.
func qwen4ExpertName(l, e int, projection string) string {
	return qwen4LayerName(l, fmt.Sprintf("mlp.experts.%d.%s.weight", e, projection))
}

func (c *tensorSource) layout(l int) (expertLayout, error) {
	y := expertLayout{hidden: c.hidden, ff: c.ff}
	n := c.hidden * c.ff
	for m, projection := range expertProjections {
		var t formats.TensorInfo
		for _, e := range []int{c.experts - 1, 0} {
			var ok bool
			if t, ok = c.ex.GetTensorInfo(c.name(l, e, projection)); !ok || tensorElems(t) != n {
				return expertLayout{}, fmt.Errorf("%s is missing or does not hold %d values", c.name(l, e, projection), n)
			}
		}
		part := expertPart{first: m, count: 1, typ: safetensors.TYPE_F_32, size: int64(4 * n)}
		scale, scaled := c.ex.GetTensorInfo(t.Name + "_scale_inv")
		switch {
		case t.Type == safetensors.TYPE_BF_16:
			part.typ, part.size = t.Type, int64(2*n)
		case t.Type == safetensors.TYPE_F_8_E_4_M_3 && scaled && scale.Type == safetensors.TYPE_F_32 && c.hidden%128 == 0 && c.ff%128 == 0:
			part.typ, part.size = formats.TYPE_FP_8_B, int64(n/128*formats.FP8B_BLOCK_BYTES)
		}
		y.parts = append(y.parts, part)
	}
	if y.parts[0].typ != y.parts[1].typ {
		return expertLayout{}, fmt.Errorf("the experts have gates of type %d and up matrices of type %d", y.parts[0].typ, y.parts[1].typ)
	}
	return y, nil
}

func (c *tensorSource) batch(l, part, first, limit int, bounce *[]byte) ([]byte, error) {
	return loadExperts(c, l, part, first, limit, bounce)
}

func (c *tensorSource) load(_, l, part, expert int, dst []byte) error {
	name, n := c.name(l, expert, expertProjections[part]), c.hidden*c.ff
	t, ok := c.ex.GetTensorInfo(name)
	if !ok {
		return fmt.Errorf("%s is missing", name)
	}
	switch len(dst) {
	case 4 * n:
		values, err := qwen4Read(c.ex, name, n)
		copy(dst, sliceAsBytes(values))
		return err
	case 2 * n:
		if t.Type != safetensors.TYPE_BF_16 || len(t.Data) != len(dst) {
			return fmt.Errorf("%s is not bfloat16 like the first expert", name)
		}
		copy(dst, t.Data)
		return nil
	}
	scale, ok := c.ex.GetTensorInfo(name + "_scale_inv")
	if !ok || t.Type != safetensors.TYPE_F_8_E_4_M_3 || scale.Type != safetensors.TYPE_F_32 {
		return fmt.Errorf("%s is not FP8 with block scales like the first expert", name)
	}
	return formats.PackFP8B(t, scale, dst)
}

func (c *tensorSource) position(l int) int64 { return int64(l) }

func (c *tensorSource) close() {}

// tierUnits is a checkpoint that may store each expert in one of the ternary tier formats (the TernaryNet GGUF, gguf.Qwen4Exp); Tiered says
// whether it does.
type tierUnits interface {
	Tiered() bool
	Expert(l, e int) (gguf.Qwen4ExpExpert, error)
}

// tierSource reads the experts of a tierUnits as backend.MoETierUnit. An expert is a single part, its whole unit, because where up and down begin in
// it depends on its formats. Every unit takes the memory of the largest one.
type tierSource struct {
	units               tierUnits
	experts, hidden, ff int
}

func (c *tierSource) layout(int) (expertLayout, error) {
	_, unit, err := tierGeometry(c.hidden, c.ff)
	return expertLayout{parts: []expertPart{{first: 0, count: 3, typ: expertTierType, size: unit}}, hidden: c.hidden, ff: c.ff}, err
}

func (c *tierSource) batch(l, part, first, limit int, bounce *[]byte) ([]byte, error) {
	return loadExperts(c, l, part, first, limit, bounce)
}

func (c *tierSource) load(_, l, _, expert int, dst []byte) error {
	x, err := c.units.Expert(l, expert)
	if err != nil {
		return err
	}
	gu, dn := backend.QuantType(x.GateUpType), backend.QuantType(x.DownType)
	header, size, err := backend.MoETierUnit(gu, dn, c.hidden, c.ff)
	if err != nil {
		return err
	}
	guBytes, _ := backend.MoETierMatBytes(gu, c.ff, c.hidden)
	dnBytes, _ := backend.MoETierMatBytes(dn, c.hidden, c.ff)
	if int64(len(x.Gate)) != guBytes || int64(len(x.Up)) != guBytes || int64(len(x.Down)) != dnBytes || size > int64(len(dst)) {
		return fmt.Errorf("matrices of %d/%d/%d bytes do not make a unit of the formats %d and %d", len(x.Gate), len(x.Up), len(x.Down), gu, dn)
	}
	n := copy(dst, header[:])
	for _, m := range [][]byte{x.Gate, x.Up, x.Down} {
		n += copy(dst[n:], m)
	}
	clear(dst[n:])
	return nil
}

func (c *tierSource) position(l int) int64 { return int64(l) }

func (c *tierSource) close() {}

// loadExperts is expertSource.batch for a source that reads its experts one by one.
func loadExperts(c expertSource, l, part, first, limit int, bounce *[]byte) ([]byte, error) {
	y, err := c.layout(l)
	if err != nil {
		return nil, err
	}
	n, size := min(limit, 2*goruntime.NumCPU()), y.parts[part].size
	buf, errs := grow(bounce, int64(n)*size), make([]error, n)
	formats.ParallelRanges(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			if err := c.load(lo, l, part, first+i, buf[int64(i)*size:][:size]); err != nil {
				errs[i] = fmt.Errorf("expert %d: %w", first+i, err)
			}
		}
	})
	return buf, errors.Join(errs...)
}
