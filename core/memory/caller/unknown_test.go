package caller

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestQuestionWordsSplitsOnPunctuationAndDedups(t *testing.T) {
	require.Equal(t, []string{"Which", "file", "defines", "Foo_bar2", "in", "modelrunner", "memory"},
		questionWords("Which file defines Foo_bar2, in modelrunner/memory? file a"))
}

// chunkTok is a toy sub-word tokenizer: a word of up to 3 letters is one piece, a longer word is spelled in pieces of 3 letters (rare words need several
// pieces, as with a BPE vocabulary).
type chunkTok struct{ wordTok }

func (c chunkTok) Encode(s string) ([]int32, error) {
	var parts []string
	for _, f := range strings.Fields(s) {
		for i := 0; len(f) > 0; i++ {
			n := min(3, len(f))
			p := f[:n]
			if i > 0 {
				p = "##" + p
			}
			parts = append(parts, p)
			f = f[n:]
		}
	}
	return c.wordTok.Encode(strings.Join(parts, " "))
}

func (c chunkTok) Decode(toks []int32) (string, error) {
	s, err := c.wordTok.Decode(toks)
	return strings.ReplaceAll(s, " ##", ""), err
}

// TestUnknownShareIsTheMassOfWordsNoBlockContains: a question whose rare word is in the store has share 0 and keeps its notes; a question whose rare word is
// nowhere in the store (while its generic words match) is mostly unknown and gets no notes; the pieces of a word alone do not make it known; a word of one
// piece that the store lacks is not a name and weighs nothing.
func TestUnknownShareIsTheMassOfWordsNoBlockContains(t *testing.T) {
	tok := chunkTok{newWordTok()}
	v, c := toyViewWith(t, toyDocs, tok)
	known, _ := tok.Encode("the ladle pours molten bronze")
	rc := c.Retrieve(v, known)
	require.Zero(t, rc.Unknown)
	require.True(t, c.Relevant(rc))

	// pieces of known words, in an order the store has never seen: a new name
	unk, _ := tok.Encode("the zorvakplen")
	rc = c.Retrieve(v, unk)
	require.NotEmpty(t, rc.Results, "the generic word still matches a block")
	require.Greater(t, rc.Unknown, UnknownMax)
	require.False(t, rc.Anchored)
	require.False(t, c.Relevant(rc), "no notes for a question about a name the store has never seen")

	// the same unknown name next to a specific word the store has (it stands in one block): the question is anchored in the store and keeps its notes
	rc = c.Retrieve(v, mustEnc(t, tok, "the ladle zorvakplen"))
	require.Greater(t, rc.Unknown, UnknownMax)
	require.True(t, rc.Anchored)
	require.True(t, c.Relevant(rc))

	// a one-piece word the store lacks (like "why" in a small corpus) is no name
	rc = c.Retrieve(v, mustEnc(t, tok, "why the ladle pours"))
	require.Zero(t, rc.Unknown)
	require.True(t, c.Relevant(rc))

	sn := v.Mem.Global().LexView()
	defer sn.Close()
	seq, _ := tok.Encode("ladle into sand")
	require.Equal(t, 1, sn.SeqDocFreq(seq, 5))
	rev, _ := tok.Encode("sand into ladle")
	require.Equal(t, 0, sn.SeqDocFreq(rev, 5), "all pieces occur in the block, but not as this sequence")
	one, _ := tok.Encode("bells")
	require.Equal(t, 1, sn.SeqDocFreq(one, 5))
	require.Zero(t, sn.SeqDocFreq(nil, 5))
}

func mustEnc(t *testing.T, tok Tokenizer, s string) []int32 {
	t.Helper()
	x, err := tok.Encode(s)
	require.NoError(t, err)
	return x
}
