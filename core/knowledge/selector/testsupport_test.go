package selector

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/graph/blocks"
	"github.com/siherrmann/modelrunner/core/knowledge"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/llmtest"
)

// errBoom is the error the failing fakes return.
var errBoom = errors.New("boom")

// fakeTok tokenises by bytes of the text (one token per byte, BOS = 1), enough to see caps and segment tables.
type fakeTok struct{}

func (fakeTok) Encode(s string, bos, _ bool) ([]int32, error) {
	var out []int32
	if bos {
		out = append(out, 1)
	}
	for i := 0; i < len(s); i++ {
		out = append(out, int32(s[i]))
	}
	return out, nil
}

// failTok is fakeTok that fails on the text fail (with BOS when bos is set) and gives no token for the text empty.
type failTok struct {
	fail     string
	failBOS  bool
	empty    string
	emptyBOS bool
}

func (f failTok) Encode(s string, bos, special bool) ([]int32, error) {
	if s == f.fail && bos == f.failBOS {
		return nil, errBoom
	}
	if s == f.empty && bos == f.emptyBOS {
		return nil, nil
	}
	return fakeTok{}.Encode(s, bos, special)
}

// fakeDev returns the scores in `scores` (indexed like the candidates) or err and keeps the layout it was given.
type fakeDev struct {
	scores []float32
	err    error
	last   *layout
	closed int
}

func (f *fakeDev) measure(_ context.Context, l *layout, _ *Config) ([]float32, error) {
	f.last = l
	return f.scores, f.err
}
func (f *fakeDev) Close() error { f.closed++; return nil }

// cfg is a valid configuration of one layer with two heads, the second weighted.
func cfg() *Config {
	return &Config{Weight: [][]float32{{0, 1}}, Group: 1, Orders: []string{"orig"}}
}

// testSamples are n distinct passages with a label and a heading that only they contain.
func testSamples(n int) []Sample {
	out := make([]Sample, n)
	for i := range out {
		topic := fmt.Sprintf("topic%02d", i)
		out[i] = Sample{
			Label:   fmt.Sprintf("docs/%s.md:%d - Heading %s", topic, i+1, topic),
			Heading: "Heading " + topic,
			Text:    fmt.Sprintf("Paragraph about %s with many words that only this passage uses: alpha%d beta%d gamma%d delta%d epsilon%d zeta%d eta%d theta%d iota%d kappa%d lambda%d mu%d.", topic, i, i, i, i, i, i, i, i, i, i, i, i),
		}
	}
	return out
}

// fakeProfiler records the probes and answers with a profile of one layer with 4 heads, head 2 the best. addErr / profErr make Add / Profile fail;
// unsupported marks the layer as not tapped (the profile then selects no head).
type fakeProfiler struct {
	probes      []*llm.RetrievalProbe
	addErr      error
	profErr     error
	unsupported bool
}

func (f *fakeProfiler) Add(_ context.Context, p *llm.RetrievalProbe) error {
	if f.addErr != nil {
		return f.addErr
	}
	f.probes = append(f.probes, p)
	return nil
}

func (f *fakeProfiler) Profile() (*llm.HeadProfile, error) {
	if f.profErr != nil {
		return nil, f.profErr
	}
	return &llm.HeadProfile{
		Layers: []blocks.AttnMassLayer{{Slot: 0, NHeads: 4, Supported: !f.unsupported}},
		MRR:    [][]float64{{0.2, 0.3, 0.9, 0.1}}, Top1: [][]float64{{0, 0, 0.8, 0}}, Share: [][]float64{{0, 0, 0, 0}},
		Probes: len(f.probes), NLast: 4,
	}, nil
}

// oracleDev ranks the first block first; err makes it fail, short returns one score too few.
type oracleDev struct {
	calls int
	err   error
	short bool
}

func (d *oracleDev) measure(_ context.Context, l *layout, _ *Config) ([]float32, error) {
	d.calls++
	if d.err != nil {
		return nil, d.err
	}
	out := make([]float32, l.nBlocks)
	out[0] = 1 // always the first block: right for roughly 1 / blocks of the probes
	if d.short {
		out = out[:len(out)-1]
	}
	return out, nil
}
func (*oracleDev) Close() error { return nil }

// tinyModel writes the toy checkpoint of the llm tests (4 layers of 2 heads, a few KiB, CPU platform) and returns its path.
func tinyModel(t *testing.T) string {
	t.Helper()
	path, _ := llmtest.WriteTinyFlintGGUF(t, 5)
	return path
}

// tinyRunner loads the toy checkpoint on the CPU platform with a BOS token (the toy tokenizer has none, the layout needs one); it is closed at the end of the test.
func tinyRunner(t *testing.T, path string) *llm.ModelRunner {
	t.Helper()
	mr, err := knowledge.OpenRunner(path, "cpu", 64<<20)
	require.NoError(t, err)
	mr.Tokenizer.SetBOS(1)
	t.Cleanup(func() { _ = mr.Close() })
	return mr
}

// tinyConfig weights every head of the toy checkpoint.
func tinyConfig() *Config {
	return &Config{Weight: [][]float32{{1, 1}, {1, 1}, {1, 1}, {1, 1}}}
}

// tinyCandidates are candidates in the toy alphabet.
var tinyCandidates = []Candidate{{ID: "1", Text: "abc def ghi"}, {ID: "2", Text: "xyz uvw"}}
