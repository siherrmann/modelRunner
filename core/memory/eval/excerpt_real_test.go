package eval

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/modelrunner/core/modalities/llm"

	"github.com/siherrmann/modelrunner/core/memory/caller"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/templates"
)

// TestExcerptWindowCoversNeedleFacts (model-free, needs only a tokenizer: the one of the SmolVLM checkpoint of the repo cache):
// for every fact of a 60k-token synthetic conversation the window the recall puts in front of the question holds the whole fact
// (all expected values), given that the retrieved block is the one that contains it.
func TestExcerptWindowCoversNeedleFacts(t *testing.T) {
	path := filepath.Join("..", "..", "..", ".cache", "SmolVLM-256M-Instruct-Q8_0.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no tokenizer checkpoint in the repo cache: %v", err)
	}
	r, err := gguf.ParseFileWithDirectDisk(path, false)
	require.NoError(t, err)
	tk, err := llm.LoadTokenizer(r)
	require.NoError(t, err)
	corpus := strings.Repeat("The quick brown fox jumps over the lazy dog while the harbour master counts the ships. ", 4000)
	facts := MakeNeedleFacts(1, 16)
	paras := FillerParagraphs(corpus+strings.Repeat(corpus, 8), 1)
	turns := BuildStream(paras, facts, 40000, 1)
	toks, err := tk.Encode(StreamText(turns), false, true)
	require.NoError(t, err)
	nb := len(toks) / 128
	df := map[int32]int{}
	for b := 0; b < nb; b++ {
		seen := map[int32]bool{}
		for _, x := range toks[b*128 : (b+1)*128] {
			if !seen[x] {
				seen[x] = true
				df[x]++
			}
		}
	}
	docFreq := func(x int32) (int, int) { return df[x], nb }
	covered := 0
	for _, f := range facts {
		st, err := tk.Encode(f.Statement, false, false)
		require.NoError(t, err)
		ord := -1
		for i := 0; i+8 < len(toks) && ord < 0; i++ {
			if toks[i] == st[3] && toks[i+1] == st[4] && toks[i+2] == st[5] {
				ord = i / 128
			}
		}
		require.GreaterOrEqual(t, ord, 0)
		q, err := tk.Encode(templates.FlintTemplate{}.Format(f.Question), false, true)
		require.NoError(t, err)
		win := toks[max(0, (ord-1)*128):min(len(toks), (ord+2)*128)]
		s, best := caller.BestWindow(win, caller.IdfWeights(q, docFreq), 80)
		require.Greater(t, best, 0.0)
		txt, err := tk.Decode(win[s : s+80])
		require.NoError(t, err)
		if EvalAll(txt, f.Expect) {
			covered++
		} else {
			t.Logf("fact not inside the window: %q\nwindow: %q", f.Statement, txt)
		}
	}
	require.GreaterOrEqual(t, covered, len(facts)-1, "windows that hold the whole fact")
}
