package modelrunner

import (
	"context"
	"fmt"
	"os"

	"github.com/siherrmann/modelrunner/core/modalities/diffusion"
	"github.com/siherrmann/modelrunner/model"
)

// imager is a loaded image model: a diffusion checkpoint of one of the paths
// of modalities/diffusion (SD 1.5, SDXL, FLUX), each of which generates images.
type imager interface {
	CreateImage(ctx context.Context, i *model.Image, emit func(model.ImageStep)) (*model.Image, error)
}

// loadImage loads the diffusion checkpoint at m.Path: a diffusers FLUX or SDXL
// folder, or else an SD 1.5 checkpoint (GGUF, safetensors file, index or
// folder) with the ControlNet and the adapter of m, which only SD 1.5 takes.
func (mr *ModelRunner) loadImage(ctx context.Context, m *model.Model) (engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// The SD 1.5 loader draws with random weights from a checkpoint it cannot
	// read, so a missing one is refused here.
	if _, err := os.Stat(m.Path); err != nil {
		return nil, fmt.Errorf("load image %s: %w", m.Path, err)
	}
	flux, sdxl := diffusion.IsFluxFolder(m.Path), diffusion.IsSDXLFolder(m.Path)
	if (flux || sdxl) && (m.ControlNet != "" || m.Adapter != "") {
		return nil, fmt.Errorf("%w: a ControlNet and an adapter are SD 1.5 options, %s is a diffusers folder", model.ErrInvalid, m.Path)
	}
	switch {
	case flux:
		r, err := diffusion.LoadFLUXRunner(m.Path, mr.o.Platform, mr.o.Offload, mr.o.Verbose)
		if err != nil {
			return nil, fmt.Errorf("load image %s: %w", m.Path, err)
		}
		m.Architecture = "flux"
		return r, nil
	case sdxl:
		r, err := diffusion.LoadSDXLRunner(m.Path, mr.o.Platform, mr.o.Offload, mr.o.Verbose)
		if err != nil {
			return nil, fmt.Errorf("load image %s: %w", m.Path, err)
		}
		if err := r.ValidateStructure(); err != nil {
			_ = r.Close()
			return nil, fmt.Errorf("load image %s: %w", m.Path, err)
		}
		m.Architecture = "sdxl"
		return r, nil
	}
	r, err := diffusion.NewTextToImageRunnerWithModel(m.Path, mr.o.Platform, mr.o.Offload, mr.o.Verbose)
	if err != nil {
		return nil, fmt.Errorf("load image %s: %w", m.Path, err)
	}
	if m.Adapter != "" {
		if err := r.SetAdapter(m.Adapter, m.AdapterScale); err != nil {
			_ = r.Close()
			return nil, fmt.Errorf("load image adapter %s: %w", m.Adapter, err)
		}
	}
	if m.ControlNet != "" {
		if err := r.LoadControlNet(m.ControlNet, 1); err != nil {
			_ = r.Close()
			return nil, fmt.Errorf("load image ControlNet %s: %w", m.ControlNet, err)
		}
	}
	m.Architecture = "sd15"
	return r, nil
}

// CreateImage generates the image i asks for on the model i.Model and returns
// i with PNG filled; emit (when not nil) hears every denoising step.
func (mr *ModelRunner) CreateImage(ctx context.Context, i *model.Image, emit func(model.ImageStep)) (*model.Image, error) {
	if err := model.Validate(i, model.TAG_CREATE); err != nil {
		return nil, err
	}
	g, done, err := engineOf[imager](mr, i.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	out, err := g.CreateImage(ctx, i, emit)
	if err != nil {
		return nil, fmt.Errorf("create image on model %q: %w", i.Model, err)
	}
	return out, nil
}
