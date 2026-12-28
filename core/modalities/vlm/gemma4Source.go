package vlm

import (
	"fmt"
	"io"
	"path/filepath"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/mmproj"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
)

// gemma4VisionSource opens the vision tower weights: the mmproj GGUF when mmprojPath is set, otherwise the safetensors
// checkpoint, whose config.json describes the tower. The caller closes the source.
func gemma4VisionSource(checkpointPath, mmprojPath string) (core.TensorFloat32Provider, io.Closer, *VisionEncoderSpec, error) {
	if mmprojPath == "" {
		r, err := safetensors.ParseFileWithDirectDisk(checkpointPath, false)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("loading vision checkpoint %q: %w", checkpointPath, err)
		}
		spec, err := Gemma4VisionSpecFromConfigJSON(filepath.Join(filepath.Dir(checkpointPath), "config.json"))
		if err != nil {
			_ = r.Close()
			return nil, nil, nil, err
		}
		return r, r, spec, nil
	}

	f, err := mmproj.Open(mmprojPath)
	if err != nil {
		return nil, nil, nil, err
	}
	spec, err := Gemma4VisionSpecFromMMProj(f)
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	provider, err := f.Provider(Gemma4VisionMMProjMappingFor(spec.HiddenDim, spec.PatchSize))
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	return provider, f, spec, nil
}

// gemma4AudioSource opens the audio tower weights: the mmproj GGUF when
// mmprojPath is set (it must carry an audio encoder), otherwise the
// safetensors checkpoint (whose config.json must carry an audio_config).
func gemma4AudioSource(checkpointPath, mmprojPath string) (core.TensorFloat32Provider, io.Closer, *Gemma4AudioSpec, error) {
	if mmprojPath == "" {
		spec, err := Gemma4AudioSpecFromConfigJSON(filepath.Join(filepath.Dir(checkpointPath), "config.json"))
		if err != nil {
			return nil, nil, nil, err
		}
		r, err := safetensors.ParseFileWithDirectDisk(checkpointPath, false)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("loading audio checkpoint %q: %w", checkpointPath, err)
		}
		return r, r, spec, nil
	}

	f, err := mmproj.Open(mmprojPath)
	if err != nil {
		return nil, nil, nil, err
	}
	spec, err := Gemma4AudioSpecFromMMProj(f)
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	provider, err := f.Provider(Gemma4AudioMMProjMapping)
	if err != nil {
		_ = f.Close()
		return nil, nil, nil, err
	}
	return provider, f, spec, nil
}
