package onnx

import (
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
	"google.golang.org/protobuf/proto"
)

// TODO: add comment
func ParseFile(filePath string) (*ModelProto, error) {
	file, err := os.Open(filePath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("failed to open ONNX file: %w", err)
	}
	defer file.Close()

	data, err := io.ReadAll(file)
	if err != nil {
		return nil, fmt.Errorf("failed to read ONNX file: %w", err)
	}

	model := &ModelProto{}
	if err := proto.Unmarshal(data, model); err != nil {
		return nil, fmt.Errorf("failed to unmarshal ONNX protobuf: %w", err)
	}

	for _, init := range model.GetGraph().GetInitializer() {
		dims := make([]uint64, len(init.GetDims()))
		for i, d := range init.GetDims() {
			dims[i] = intconv.Wrap[uint64](d) // a negative one is out of the range CheckShape accepts
		}
		if _, err := formats.CheckShape(dims); err != nil {
			return nil, fmt.Errorf("ONNX initializer %q: %w", init.GetName(), err)
		}
	}

	return model, nil
}

// ONNXExtractor implements formats.LayerWeightExtractor for ONNX model structures.
type ONNXExtractor struct {
	model         *ModelProto
	config        formats.ModelConfig
	tensors       map[string]*TensorProto
	mappedTensors map[string]formats.TensorInfo
}

// TODO: add comment
func NewONNXExtractor(model *ModelProto) *ONNXExtractor {
	ext := &ONNXExtractor{
		model:         model,
		tensors:       make(map[string]*TensorProto),
		mappedTensors: make(map[string]formats.TensorInfo),
	}

	if model.Graph != nil {
		for _, init := range model.Graph.Initializer {
			ext.tensors[init.GetName()] = init
		}
	}

	ext.populateMappedTensors()
	ext.config = ext.extractConfig()
	return ext
}

func (e *ONNXExtractor) GetModelConfig() formats.ModelConfig {
	return e.config
}

func (e *ONNXExtractor) GetMappedTensors() map[string]formats.TensorInfo {
	return e.mappedTensors
}

func (e *ONNXExtractor) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	tInfo, ok := e.mappedTensors[name]
	return tInfo, ok
}

func (e *ONNXExtractor) ExtractLayerWeights(layerIdx int) (map[string][]byte, error) {
	weights := make(map[string][]byte)
	prefix := fmt.Sprintf("blk.%d.", layerIdx)
	for name, tInfo := range e.mappedTensors {
		if strings.HasPrefix(name, prefix) {
			weights[name] = tInfo.Data
		}
	}
	return weights, nil
}

func (e *ONNXExtractor) GetNonLayerWeights() (map[string][]byte, error) {
	weights := make(map[string][]byte)
	nonLayerKeys := []string{"token_embd.weight", "output_norm.weight", "output.weight"}
	for _, key := range nonLayerKeys {
		if tInfo, ok := e.mappedTensors[key]; ok {
			weights[key] = tInfo.Data
		}
	}
	return weights, nil
}

func (e *ONNXExtractor) populateMappedTensors() {
	nonLayerRules := []struct {
		suffix string
		gguf   string
	}{
		{"embed_tokens.weight", "token_embd.weight"},
		{"embeddings.word_embeddings.weight", "token_embd.weight"},
		{"word_embeddings.weight", "token_embd.weight"},
		{"norm.weight", "output_norm.weight"},
		{"ln_f.weight", "output_norm.weight"},
		{"lm_head.weight", "output.weight"},
	}

	convertDims := func(dims []int64) []uint64 {
		res := make([]uint64, len(dims))
		for i, d := range dims {
			res[i] = intconv.To[uint64](d)
		}
		return res
	}

	convertONNXType := func(dataType int32) uint32 {
		switch dataType {
		case 1:
			return 0
		case 10:
			return 1
		case 3:
			return 24
		default:
			return 0
		}
	}

	if e.model.Graph != nil {
		for _, init := range e.model.Graph.Initializer {
			name := init.GetName()
			_, isLayer := parseONNXLayerIndex(name)
			if !isLayer {
				for _, rule := range nonLayerRules {
					if strings.HasSuffix(name, rule.suffix) && suffixOnBoundary(name, rule.suffix) {
						e.mappedTensors[rule.gguf] = formats.TensorInfo{
							Name:        rule.gguf,
							Dims:        convertDims(init.Dims),
							Type:        convertONNXType(init.GetDataType()),
							Data:        init.RawData,
							SizeInBytes: uint64(len(init.RawData)),
						}
						break
					}
				}
			}
		}
	}

	currentLayer := -1
	postNormSeen := false
	attnMatMulCount := 0
	mlpMatMulCount := 0

	directLayerRules := []struct {
		suffix string
		gguf   string
	}{
		{"self_attn.q_proj.weight", "attn_q.weight"},
		{"attn.q_proj.weight", "attn_q.weight"},
		{"self_attn.k_proj.weight", "attn_k.weight"},
		{"attn.k_proj.weight", "attn_k.weight"},
		{"self_attn.v_proj.weight", "attn_v.weight"},
		{"attn.v_proj.weight", "attn_v.weight"},
		{"self_attn.o_proj.weight", "attn_output.weight"},
		{"attn.o_proj.weight", "attn_output.weight"},
		{"attn.c_proj.weight", "attn_output.weight"},
		{"mlp.gate_proj.weight", "ffn_gate.weight"},
		{"mlp.up_proj.weight", "ffn_up.weight"},
		{"mlp.down_proj.weight", "ffn_down.weight"},
	}

	if e.model.Graph != nil {
		for _, init := range e.model.Graph.Initializer {
			name := init.GetName()

			if strings.HasSuffix(name, "input_layernorm.weight") {
				idx, ok := parseONNXLayerIndex(name)
				if ok {
					currentLayer = idx
					postNormSeen = false
					attnMatMulCount = 0
					mlpMatMulCount = 0

					genericName := fmt.Sprintf("blk.%d.input_layernorm.weight", currentLayer)
					e.mappedTensors[genericName] = formats.TensorInfo{
						Name:        genericName,
						Dims:        convertDims(init.Dims),
						Type:        convertONNXType(init.GetDataType()),
						Data:        init.RawData,
						SizeInBytes: uint64(len(init.RawData)),
					}
				}
				continue
			}

			if strings.HasSuffix(name, "post_attention_layernorm.weight") {
				if currentLayer >= 0 {
					postNormSeen = true
					genericName := fmt.Sprintf("blk.%d.post_attention_layernorm.weight", currentLayer)
					e.mappedTensors[genericName] = formats.TensorInfo{
						Name:        genericName,
						Dims:        convertDims(init.Dims),
						Type:        convertONNXType(init.GetDataType()),
						Data:        init.RawData,
						SizeInBytes: uint64(len(init.RawData)),
					}
				}
				continue
			}

			isDirectMapped := false
			for _, rule := range directLayerRules {
				if strings.HasSuffix(name, rule.suffix) {
					idx, ok := parseONNXLayerIndex(name)
					if ok {
						genericName := fmt.Sprintf("blk.%d.%s", idx, rule.gguf)
						e.mappedTensors[genericName] = formats.TensorInfo{
							Name:        genericName,
							Dims:        convertDims(init.Dims),
							Type:        convertONNXType(init.GetDataType()),
							Data:        init.RawData,
							SizeInBytes: uint64(len(init.RawData)),
						}
						isDirectMapped = true
						break
					}
				}
			}
			if isDirectMapped {
				continue
			}

			if strings.Contains(name, "MatMul") && currentLayer >= 0 {
				if !postNormSeen {
					var genericName string
					switch attnMatMulCount {
					case 0:
						genericName = fmt.Sprintf("blk.%d.attn_q.weight", currentLayer)
					case 1:
						genericName = fmt.Sprintf("blk.%d.attn_k.weight", currentLayer)
					case 2:
						genericName = fmt.Sprintf("blk.%d.attn_v.weight", currentLayer)
					case 3:
						genericName = fmt.Sprintf("blk.%d.attn_output.weight", currentLayer)
					}
					if genericName != "" {
						e.mappedTensors[genericName] = formats.TensorInfo{
							Name:        genericName,
							Dims:        convertDims(init.Dims),
							Type:        convertONNXType(init.GetDataType()),
							Data:        init.RawData,
							SizeInBytes: uint64(len(init.RawData)),
						}
						attnMatMulCount++
					}
				} else {
					var genericName string
					switch mlpMatMulCount {
					case 0:
						genericName = fmt.Sprintf("blk.%d.ffn_gate.weight", currentLayer)
					case 1:
						genericName = fmt.Sprintf("blk.%d.ffn_up.weight", currentLayer)
					case 2:
						genericName = fmt.Sprintf("blk.%d.ffn_down.weight", currentLayer)
					}
					if genericName != "" {
						e.mappedTensors[genericName] = formats.TensorInfo{
							Name:        genericName,
							Dims:        convertDims(init.Dims),
							Type:        convertONNXType(init.GetDataType()),
							Data:        init.RawData,
							SizeInBytes: uint64(len(init.RawData)),
						}
						mlpMatMulCount++
					}
				}
			}
		}
	}
}

func (e *ONNXExtractor) extractConfig() formats.ModelConfig {
	cfg := formats.ModelConfig{
		Architecture:  "llama",
		ContextLength: 2048,
		RMSNormEPS:    1e-5,
		RopeTheta:     10000.0,
		ScalingFactor: 1.0,
	}

	if emb, ok := e.mappedTensors["token_embd.weight"]; ok && len(emb.Dims) == 2 {
		cfg.VocabularySize = intconv.To[uint32](emb.Dims[0])
		cfg.EmbeddingDim = intconv.To[uint32](emb.Dims[1])
	}

	maxLayer := -1
	for name := range e.mappedTensors {
		if strings.HasPrefix(name, "blk.") {
			parts := strings.Split(name, ".")
			if len(parts) >= 2 {
				idx, err := strconv.Atoi(parts[1])
				if err == nil && idx > maxLayer {
					maxLayer = idx
				}
			}
		}
	}
	if maxLayer >= 0 {
		cfg.BlockCount = uint32(maxLayer + 1)
	}

	if q, ok := e.mappedTensors["blk.0.attn_q.weight"]; ok && len(q.Dims) == 2 && cfg.EmbeddingDim > 0 {
		projDim := q.Dims[0]
		if intconv.To[uint32](q.Dims[1]) != cfg.EmbeddingDim {
			projDim = q.Dims[1]
		}
		headDim := uint32(64)
		if projDim%128 == 0 && projDim/128 > 0 {
			headDim = 128
		}
		cfg.HeadDim = headDim
		cfg.HeadCount = intconv.To[uint32](projDim) / headDim
		cfg.KVHeadCount = cfg.HeadCount

		if k, ok := e.mappedTensors["blk.0.attn_k.weight"]; ok && len(k.Dims) == 2 {
			kProjDim := k.Dims[0]
			if intconv.To[uint32](k.Dims[1]) != cfg.EmbeddingDim {
				kProjDim = k.Dims[1]
			}
			cfg.KVHeadCount = intconv.To[uint32](kProjDim) / headDim
		}
	} else {
		cfg.HeadCount = 32
		cfg.HeadDim = 128
		cfg.KVHeadCount = 32
	}

	if gate, ok := e.mappedTensors["blk.0.ffn_gate.weight"]; ok && len(gate.Dims) == 2 {
		if intconv.To[uint32](gate.Dims[0]) == cfg.EmbeddingDim {
			cfg.IntermediateDim = intconv.To[uint32](gate.Dims[1])
		} else {
			cfg.IntermediateDim = intconv.To[uint32](gate.Dims[0])
		}
	} else if cfg.EmbeddingDim > 0 {
		cfg.IntermediateDim = (cfg.EmbeddingDim * 8) / 3
	}

	if e.model.Graph != nil {
		for _, node := range e.model.Graph.Node {
			if node.GetOpType() == "RMSNorm" || node.GetOpType() == "LayerNormalization" {
				for _, attr := range node.Attribute {
					if attr.GetName() == "epsilon" {
						cfg.RMSNormEPS = attr.GetF()
						break
					}
				}
			}
		}
	}

	return cfg
}

func parseONNXLayerIndex(name string) (int, bool) {
	parts := strings.Split(name, ".")
	for i := 0; i < len(parts)-1; i++ {
		p := parts[i]
		if p == "layers" || p == "h" || p == "layer" || p == "blk" {
			idx, err := strconv.Atoi(parts[i+1])
			if err == nil {
				return idx, true
			}
		}
	}
	return -1, false
}

// suffixOnBoundary reports whether name may match the given non-layer suffix rule.
// The generic "norm.weight" rule must not swallow the per-layer norms
// (input_layernorm.weight, post_attention_layernorm.weight) that merely end with
// the same characters; real final norms such as final_layernorm.weight,
// final_layer_norm.weight and final_norm.weight still match.
func suffixOnBoundary(name, suffix string) bool {
	if suffix != "norm.weight" {
		return true
	}
	return !strings.HasSuffix(name, "input_layernorm.weight") &&
		!strings.HasSuffix(name, "post_attention_layernorm.weight")
}
