package encoder

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	"github.com/siherrmann/modelrunner/core/media/text"
)

// TODO: add comment
func LoadFromHFDirectory(ctx backend.DriverContext, eng backend.MathEngine, path string, doLowerCaseOverride *bool) (model *LoadedModel, extractor formats.LayerWeightExtractor, closeFn func() error, err error) {
	dir := path
	sfPath := path
	if strings.HasSuffix(strings.ToLower(path), ".safetensors") {
		dir = filepath.Dir(path)
	} else {
		sfPath = filepath.Join(dir, "model.safetensors")
	}

	reader, err := safetensors.ParseFile(sfPath)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("encoder: load %s: %w", sfPath, err)
	}
	sfExtractor := safetensors.NewSafetensorsExtractor(reader)

	useFairseqOffset := sfExtractor.GetModelConfig().PositionIDOffset > 0

	tok, err := loadTokenizerForDirectory(dir, doLowerCaseOverride)
	if err != nil {
		_ = reader.Close()
		return nil, nil, nil, err
	}
	if useFairseqOffset {
		tok = newFairseqOffsetTokenizer(tok)
	}

	m, err := Load(ctx, eng, sfExtractor, tok)
	if err != nil {
		_ = reader.Close()
		return nil, nil, nil, err
	}

	return m, sfExtractor, reader.Close, nil
}

// TODO: add comment
func loadTokenizerForDirectory(dir string, doLowerCaseOverride *bool) (modelTokenizer, error) {
	vocabPath := filepath.Join(dir, "vocab.txt")
	if _, err := os.Stat(vocabPath); err == nil {
		vocab, err := loadVocabTxt(vocabPath)
		if err != nil {
			return nil, fmt.Errorf("encoder: load %s: %w", vocabPath, err)
		}
		doLowerCase := true
		if doLowerCaseOverride != nil {
			doLowerCase = *doLowerCaseOverride
		} else if v, ok := readDoLowerCase(filepath.Join(dir, "tokenizer_config.json")); ok {
			doLowerCase = v
		}
		tok := &text.WordPieceTokenizer{}
		if err := tok.InitFromVocab(vocab, doLowerCase); err != nil {
			return nil, fmt.Errorf("encoder: WordPiece tokenizer init: %w", err)
		}
		return tok, nil
	}

	spmPath := filepath.Join(dir, "spm.model")
	data, err := os.ReadFile(spmPath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("encoder: no vocab.txt or spm.model found in %s", dir)
	}
	tok, err := text.LoadUnigramTokenizerFromSPM(data)
	if err != nil {
		return nil, fmt.Errorf("encoder: %s: %w", spmPath, err)
	}
	return tok, nil
}

// TODO: add comment
func loadVocabTxt(path string) ([]string, error) {
	f, err := os.Open(path) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var vocab []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		vocab = append(vocab, strings.TrimRight(sc.Text(), "\r\n"))
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(vocab) == 0 {
		return nil, fmt.Errorf("empty vocabulary")
	}
	return vocab, nil
}

// TODO: add comment
func readDoLowerCase(path string) (bool, bool) {
	data, err := os.ReadFile(path) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return false, false
	}
	var cfg struct {
		DoLowerCase *bool `json:"do_lower_case"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil || cfg.DoLowerCase == nil {
		return false, false
	}
	return *cfg.DoLowerCase, true
}
