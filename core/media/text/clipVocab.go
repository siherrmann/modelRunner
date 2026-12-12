package text

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// clipVocabMinTokens is the size below which a loaded vocabulary cannot be the
// CLIP BPE vocabulary (49408 entries); anything smaller is rejected instead of
// being used to tokenise prompts into garbage.
const clipVocabMinTokens = 40000

// CLIPVocabSearch describes where to look for the CLIP BPE vocabulary
// (vocab.json) and merge list (merges.txt).
type CLIPVocabSearch struct {
	// Vocab and Merges are explicit paths (the --vocab/--merges flags). An
	// explicit path that does not exist is an error: it is never replaced by a
	// different vocabulary. A Vocab without Merges looks for merges.txt next to it.
	Vocab, Merges string
	// ModelPath is the model file or directory the vocabulary belongs to. The
	// directory of the model, its openai_clip/ and tokenizer/ subdirectories and
	// the tokenizer/ directory next to it (diffusers layout) are searched.
	ModelPath string
	// Executable and WorkDir override os.Executable() and the working directory.
	Executable, WorkDir string
	// SourceDir overrides the directory of this source file (the module root is
	// found from it for binaries built from a source tree).
	SourceDir string
}

// clipVocabEnv is the resolved environment of a search.
type clipVocabEnv struct{ exe, cwd, src string }

func (s CLIPVocabSearch) env() clipVocabEnv {
	e := clipVocabEnv{exe: s.Executable, cwd: s.WorkDir, src: s.SourceDir}
	if e.exe == "" {
		e.exe, _ = os.Executable()
	}
	if e.cwd == "" {
		e.cwd, _ = os.Getwd()
	}
	if e.src == "" {
		if _, file, _, ok := runtime.Caller(0); ok {
			e.src = filepath.Dir(file)
		}
	}
	return e
}

// ResolveCLIPVocabulary finds the vocab.json and merges.txt of the CLIP
// tokenizer deterministically. The order is: explicit paths; next to the model;
// the well-known .cache/openai_clip directory under the executable's directory,
// under the module root found from the executable, from the working directory
// and from the source tree this binary was built from. When nothing is found
// the error names every location that was searched; there is no fallback to a
// default vocabulary.
func ResolveCLIPVocabulary(s CLIPVocabSearch) (vocabPath, mergesPath string, err error) {
	return findCLIPVocabulary(s, s.env())
}

func findCLIPVocabulary(s CLIPVocabSearch, env clipVocabEnv) (string, string, error) {
	if s.Vocab != "" {
		if !isFile(s.Vocab) {
			return "", "", fmt.Errorf("CLIP vocabulary %q (explicit --vocab) does not exist", s.Vocab)
		}
		merges := s.Merges
		if merges == "" {
			merges = filepath.Join(filepath.Dir(s.Vocab), "merges.txt")
		}
		if !isFile(merges) {
			return "", "", fmt.Errorf("CLIP merges file %q does not exist (pass --merges, or put merges.txt next to the vocabulary)", merges)
		}
		return s.Vocab, merges, nil
	}
	if s.Merges != "" {
		return "", "", fmt.Errorf("CLIP merges file %q was given without a vocabulary (--vocab)", s.Merges)
	}

	var dirs []string
	add := func(d string) {
		if d == "" {
			return
		}
		d = filepath.Clean(d)
		for _, have := range dirs {
			if have == d {
				return
			}
		}
		dirs = append(dirs, d)
	}
	if s.ModelPath != "" {
		md := s.ModelPath
		if info, err := os.Stat(md); err != nil || !info.IsDir() {
			md = filepath.Dir(md)
		}
		add(md)
		add(filepath.Join(md, "openai_clip"))
		add(filepath.Join(md, "tokenizer"))
		add(filepath.Join(md, "..", "tokenizer"))
	}
	wellKnown := func(base string) {
		add(filepath.Join(base, ".cache", "openai_clip"))
		add(filepath.Join(base, "modelrunner", ".cache", "openai_clip"))
	}
	if env.exe != "" {
		wellKnown(filepath.Dir(env.exe))
	}
	for _, start := range []string{env.exe, env.cwd, env.src} {
		if start == "" {
			continue
		}
		if root := moduleRoot(start); root != "" {
			wellKnown(root)
		}
	}
	if env.cwd != "" {
		wellKnown(env.cwd)
	}

	for _, d := range dirs {
		v, m := filepath.Join(d, "vocab.json"), filepath.Join(d, "merges.txt")
		if isFile(v) && isFile(m) {
			return v, m, nil
		}
	}
	return "", "", fmt.Errorf("no CLIP vocabulary found (vocab.json + merges.txt): searched %s; pass --vocab and --merges or place them in a .cache/openai_clip directory under the repository",
		strings.Join(dirs, ", "))
}

// moduleRoot walks up from start looking for go.work or go.mod and returns the
// directory that holds it ("" when there is none).
func moduleRoot(start string) string {
	dir := start
	if info, err := os.Stat(dir); err != nil || !info.IsDir() {
		dir = filepath.Dir(dir)
	}
	for i := 0; i < 12; i++ {
		if isFile(filepath.Join(dir, "go.work")) {
			return dir
		}
		if isFile(filepath.Join(dir, "go.mod")) {
			if parent := filepath.Dir(dir); parent != dir && isFile(filepath.Join(parent, "go.work")) {
				return parent
			}
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return ""
}

func isFile(p string) bool {
	info, err := os.Stat(p)
	return err == nil && !info.IsDir()
}

// LoadCLIPTokenizer resolves the vocabulary with ResolveCLIPVocabulary and
// returns a tokenizer initialised from it. A vocabulary that is missing, cannot
// be parsed, has no merges or is too small to be the CLIP vocabulary is an
// error: the tokenizer is never left empty or filled with a substitute.
func LoadCLIPTokenizer(s CLIPVocabSearch) (*CLIPTokenizer, error) {
	vocab, merges, err := ResolveCLIPVocabulary(s)
	if err != nil {
		return nil, err
	}
	return loadCLIPTokenizerFiles(vocab, merges)
}

func loadCLIPTokenizerFiles(vocab, merges string) (*CLIPTokenizer, error) {
	u, err := ExtractCLIPVocabulary(vocab, merges)
	if err != nil {
		return nil, fmt.Errorf("CLIP vocabulary %q: %w", vocab, err)
	}
	if u.Size() < clipVocabMinTokens {
		return nil, fmt.Errorf("CLIP vocabulary %q has %d tokens, want the 49408-token CLIP vocabulary", vocab, u.Size())
	}
	if len(u.BPEMerges) == 0 {
		return nil, fmt.Errorf("CLIP merges file %q holds no merge rules", merges)
	}
	t := NewCLIPTokenizer()
	t.populateVocab(u)
	return t, nil
}

// SetPadToken sets the id used to fill the sequence after the end token. CLIP
// ViT-L pads with the end token (49407, the default); OpenCLIP bigG pads with
// "!" (id 0).
func (t *CLIPTokenizer) SetPadToken(id int) { t.padTokenID = id }

// EndIndex returns the index of the first end token of a tokenised prompt, i.e.
// the position whose hidden state is the pooled output of the CLIP text model.
func (t *CLIPTokenizer) EndIndex(tokens []int) int {
	for i, id := range tokens {
		if id == t.endTokenID {
			return i
		}
	}
	return len(tokens) - 1
}
