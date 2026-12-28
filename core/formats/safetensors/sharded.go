package safetensors

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/siherrmann/modelrunner/core/formats"
)

// IndexJSON represents a HuggingFace sharded safetensors index file.
type IndexJSON struct {
	Metadata  map[string]any    `json:"metadata"`
	WeightMap map[string]string `json:"weight_map"`
}

// MultiReader manages a collection of sharded .safetensors files transparently as a single repository.
type MultiReader struct {
	baseDir   string
	weightMap map[string]string
	readers   map[string]*Reader
	mu        sync.RWMutex
}

// TODO: add comment
func ParseIndexFile(indexPath string) (*MultiReader, error) {
	data, err := os.ReadFile(indexPath) // #nosec G304 -- a file of the checkpoint the caller names
	if err != nil {
		return nil, fmt.Errorf("failed to read safetensors index file: %w", err)
	}

	var idx IndexJSON
	if err := json.Unmarshal(data, &idx); err != nil {
		return nil, fmt.Errorf("failed to unmarshal safetensors index JSON: %w", err)
	}

	baseDir := filepath.Dir(indexPath)
	return &MultiReader{
		baseDir:   baseDir,
		weightMap: idx.WeightMap,
		readers:   make(map[string]*Reader),
	}, nil
}

// TODO: add comment
func ParseDir(dirPath string) (*MultiReader, error) {
	indexCandidates := []string{
		"model.safetensors.index.json",
		"diffusion_pytorch_model.safetensors.index.json",
		"model_index.json",
	}

	for _, cand := range indexCandidates {
		idxPath := filepath.Join(dirPath, cand)
		if info, err := os.Stat(idxPath); err == nil && !info.IsDir() {
			mr, err := ParseIndexFile(idxPath)
			if err == nil && len(mr.weightMap) > 0 {
				return mr, nil
			}
		}
	}

	entries, err := os.ReadDir(dirPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read directory: %w", err)
	}

	weightMap := make(map[string]string)
	readers := make(map[string]*Reader)

	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".safetensors") {
			continue
		}

		filePath := filepath.Join(dirPath, entry.Name())
		r, err := ParseFile(filePath)
		if err != nil {
			for _, openR := range readers {
				_ = openR.Close()
			}
			return nil, fmt.Errorf("failed to parse safetensors file %q: %w", entry.Name(), err)
		}

		readers[entry.Name()] = r
		for tensorName := range r.Tensors() {
			weightMap[tensorName] = entry.Name()
		}
	}

	if len(weightMap) == 0 {
		return nil, fmt.Errorf("no safetensors files found in directory %q", dirPath)
	}

	return &MultiReader{
		baseDir:   dirPath,
		weightMap: weightMap,
		readers:   readers,
	}, nil
}

// TODO: add comment
func (mr *MultiReader) HasTensor(name string) bool {
	mr.mu.RLock()
	defer mr.mu.RUnlock()
	_, ok := mr.weightMap[name]
	return ok
}

// TODO: add comment
func (mr *MultiReader) TensorNames() []string {
	mr.mu.RLock()
	defer mr.mu.RUnlock()

	names := make([]string, 0, len(mr.weightMap))
	for name := range mr.weightMap {
		names = append(names, name)
	}
	return names
}

// TODO: add comment
func (mr *MultiReader) getReaderForFile(filename string) (*Reader, error) {
	// Index file names come from untrusted JSON; reject absolute paths and any
	// name that escapes baseDir (e.g. "../x" or "a/../../x").
	if !filepath.IsLocal(filename) {
		return nil, fmt.Errorf("invalid shard file name %q: must be a relative path inside the model directory", filename)
	}

	mr.mu.RLock()
	if r, ok := mr.readers[filename]; ok {
		mr.mu.RUnlock()
		return r, nil
	}
	mr.mu.RUnlock()

	mr.mu.Lock()
	defer mr.mu.Unlock()

	if r, ok := mr.readers[filename]; ok {
		return r, nil
	}

	filePath := filepath.Join(mr.baseDir, filename)
	r, err := ParseFile(filePath)
	if err != nil {
		return nil, fmt.Errorf("failed to parse shard %q: %w", filename, err)
	}

	mr.readers[filename] = r
	return r, nil
}

// TODO: add comment
func (mr *MultiReader) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	mr.mu.RLock()
	filename, ok := mr.weightMap[name]
	mr.mu.RUnlock()

	if !ok {
		return formats.TensorInfo{}, false
	}

	r, err := mr.getReaderForFile(filename)
	if err != nil {
		return formats.TensorInfo{}, false
	}

	return r.GetTensorInfo(name)
}

// TODO: add comment
func (mr *MultiReader) GetTensorFloat32(name string) ([]float32, error) {
	mr.mu.RLock()
	filename, ok := mr.weightMap[name]
	mr.mu.RUnlock()

	if !ok {
		return nil, fmt.Errorf("tensor %q not found in sharded safetensors index", name)
	}

	r, err := mr.getReaderForFile(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to get shard %q for tensor %q: %w", filename, name, err)
	}

	return r.GetTensorFloat32(name)
}

// TODO: add comment
func (mr *MultiReader) ReleasePageCache() error {
	mr.mu.RLock()
	defer mr.mu.RUnlock()

	var errs []error
	for name, r := range mr.readers {
		if err := r.ReleasePageCache(); err != nil {
			errs = append(errs, fmt.Errorf("shard %q: %w", name, err))
		}
	}
	if len(errs) > 0 {
		return fmt.Errorf("errors releasing sharded safetensors page cache: %v", errs)
	}
	return nil
}

func (mr *MultiReader) Close() error {
	mr.mu.Lock()
	defer mr.mu.Unlock()

	var errs []error
	for name, r := range mr.readers {
		if err := r.Close(); err != nil {
			errs = append(errs, fmt.Errorf("error closing shard %q: %w", name, err))
		}
	}
	mr.readers = make(map[string]*Reader)
	if len(errs) > 0 {
		return fmt.Errorf("errors closing sharded safetensors reader: %v", errs)
	}
	return nil
}
