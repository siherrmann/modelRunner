package llm

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	gengine "github.com/siherrmann/gpuer/core/engine"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/templates"
)

// Supporting pieces of the runner that are not the model itself: tokenizer
// loading, the plan splitter, scratch-buffer sizing, and the GPU profile
// reporters.

func LoadTokenizer(reader *gguf.Reader) (*text.BPETokenizer, error) {
	uVocab, err := text.ExtractFromGGUF(reader)
	if err != nil || uVocab.Size() == 0 {
		return nil, fmt.Errorf("failed to extract tokenizer vocabulary from GGUF metadata: %v", err)
	}

	tok := &text.BPETokenizer{}
	specialTokens := map[string]int32{
		"<unk>": intconv.Wrap[int32](uVocab.SpecialTokens.UNK),
		"<s>":   intconv.Wrap[int32](uVocab.SpecialTokens.BOS),
		"</s>":  intconv.Wrap[int32](uVocab.SpecialTokens.EOS),
		"<bos>": intconv.Wrap[int32](uVocab.SpecialTokens.BOS),
		"<eos>": intconv.Wrap[int32](uVocab.SpecialTokens.EOS),
	}
	for id, str := range uVocab.IDToToken {
		if (strings.HasPrefix(str, "<") && strings.HasSuffix(str, ">")) ||
			(strings.HasPrefix(str, "[") && strings.HasSuffix(str, "]")) ||
			(strings.HasPrefix(str, "<|") && strings.HasSuffix(str, ">")) ||
			(strings.HasPrefix(str, "<") && strings.HasSuffix(str, "|>")) {
			specialTokens[str] = int32(id)
		}
	}
	tokModel, _ := reader.GetMetadataString("tokenizer.ggml.model")
	if tokModel == "" {
		tokModel, _ = reader.GetMetadataString("text.ggml.model")
	}

	if err := tok.InitFromGGUF(uVocab.IDToToken, uVocab.Scores, specialTokens, tokModel); err != nil {
		return nil, err
	}
	if bos, okB := reader.GetMetadataUint32("tokenizer.ggml.bos_token_id"); okB {
		tok.SetBOS(intconv.Wrap[int32](bos))
	}
	if eos, okE := reader.GetMetadataUint32("tokenizer.ggml.eos_token_id"); okE {
		tok.SetEOS(intconv.Wrap[int32](eos))
	}
	if len(uVocab.BPEMerges) > 0 {
		tok.InitMergesMap(uVocab.BPEMerges)
	}
	pre, _ := reader.GetMetadataString("tokenizer.ggml.pre")
	tok.SetPreTokenizer(pre)
	arch, _ := reader.GetMetadataString("general.architecture")
	if tmpl, ok := templates.DetectTemplate(arch, tok).(templates.ReplyTokenizer); ok {
		for name, text := range tmpl.ReplyTokens() {
			if id := tok.LookupToken(name); id >= 0 {
				tok.SetTokenText(id, text)
			}
		}
	}
	// Generation ends on any of the end-of-generation ids of the file, not just the single eos id.
	if ids, ok := reader.GetMetadataUint32Slice("tokenizer.ggml.eog_token_ids"); ok {
		for _, id := range ids {
			tok.AddStopID(intconv.Wrap[int32](id))
		}
	}
	if !reader.AddsBOS() {
		tok.SetBOS(-1) // Encode prepends nothing, whatever id the metadata or the vocabulary scan named
	}
	return tok, nil
}

func LoadTokenizerFromJSON(jsonPath string) (*text.BPETokenizer, error) {
	uVocab, err := text.ExtractFromJSON(jsonPath)
	if err != nil || uVocab.Size() == 0 {
		return nil, fmt.Errorf("failed to extract tokenizer vocabulary from JSON: %v", err)
	}

	tok := &text.BPETokenizer{}
	special := map[string]int32{}
	for id, str := range uVocab.IDToToken {
		if (strings.HasPrefix(str, "<") && strings.HasSuffix(str, ">")) ||
			(strings.HasPrefix(str, "[") && strings.HasSuffix(str, "]")) ||
			(strings.HasPrefix(str, "<|") && strings.HasSuffix(str, ">")) ||
			(strings.HasPrefix(str, "<") && strings.HasSuffix(str, "|>")) {
			special[str] = int32(id)
		}
	}
	if err := tok.InitFromGGUF(uVocab.IDToToken, uVocab.Scores, special, ""); err != nil {
		return nil, err
	}
	return tok, nil
}

// TODO: add comment
func resolveGenerationStopIDs(dir string) ([]int32, error) {
	tryFile := func(name string) ([]int32, error) {
		path := filepath.Join(dir, name)
		data, err := os.ReadFile(path) // #nosec G304 -- a file of the checkpoint the caller names
		if err != nil {
			return nil, nil
		}
		var cfg struct {
			EOSTokenID json.RawMessage `json:"eos_token_id"`
		}
		if err := json.Unmarshal(data, &cfg); err != nil || len(cfg.EOSTokenID) == 0 {
			return nil, nil
		}
		var single int32
		if err := json.Unmarshal(cfg.EOSTokenID, &single); err == nil {
			return []int32{single}, nil
		}
		var multi []int32
		if err := json.Unmarshal(cfg.EOSTokenID, &multi); err == nil {
			return multi, nil
		}
		return nil, fmt.Errorf("%s: eos_token_id is neither a number nor an array of numbers", path)
	}

	ids, err := tryFile("generation_config.json")
	if err != nil {
		return nil, err
	}
	if len(ids) > 0 {
		return ids, nil
	}
	return tryFile("config.json")
}

func getQuantString(ggufType uint32) string {
	switch ggufType {
	case 2:
		return "q4_0"
	case 12:
		return "q4_k"
	case 14:
		return "q6_k"
	case 8:
		return "q8_0"
	case 142:
		return "pq2_0"
	default:
		return "q4_k"
	}
}

func (mr *ModelRunner) EnsureBuffers(minSize int) error {
	if minSize <= 0 {
		minSize = 1048576 * 4
	}
	if mr.vmRunner == nil {
		mr.vmRunner = gengine.NewVMRunner(mr.Gpuer.Driver, mr.Gpuer.Engine)
	}
	actPoolFloats := (minSize + 65536) / 4
	if err := mr.vmRunner.EnsureBuffers(actPoolFloats); err != nil {
		return err
	}
	mr.actPool = mr.vmRunner.ActivationPool()
	mr.actPoolSize = int(mr.actPool.Size())
	mr.syncPLEBuffers()
	return nil
}

// TODO: add comment
func (mr *ModelRunner) syncPLEBuffers() {
	if mr.vmRunner == nil || mr.pleEmbedder == nil {
		return
	}
	mr.vmRunner.SetPLEBuffers(
		mr.pleEmbedder.PerLayerTokenEmbd(),
		mr.pleEmbedder.PerLayerModelProj(),
		mr.pleEmbedder.PerLayerProjNorm(),
	)
}

func (mr *ModelRunner) ActPool() backend.DevicePtr {
	return mr.actPool
}

func (mr *ModelRunner) DStatePtr() backend.DevicePtr {
	return mr.dStatePtr
}
