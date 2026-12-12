package diffusion

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats/safetensors"
	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/modalities/diffusion/graphs"
	"github.com/siherrmann/modelrunner/model"
)

// ControlNet support for SD 1.5.
//
// A ControlNet (lllyasviel/control_v11p_sd15_canny and friends, diffusers
// ControlNetModel layout) is a copy of the U-Net encoder and middle block, a
// small convolutional embedding of the control image, and one 1x1 "zero
// convolution" per skip connection. It runs inside the same compiled program as
// the U-Net, once per noise prediction: it reads the same latents, timestep and
// text context, adds the embedded control image to its conv_in output, and
// produces one residual per skip connection plus one for the middle block, each
// multiplied by the conditioning scale. The U-Net adds those residuals to its
// skip connections and to the middle block output (graphs.BuildControlNet and
// graphs.BuildUNetControlled). Nothing is computed on the host at inference time;
// the weights are resolved once and live on the device like the U-Net's.
//
// Image decoding and resizing of the control image happens once per generation
// in modelrunner/media/image (like every other model input), before any device
// buffer exists.

// ControlNetRunner holds a loaded ControlNet checkpoint.
type ControlNetRunner struct {
	Base *core.BaseModelRunner
	// Provider exposes the checkpoint's tensors under the ldm names the weight
	// resolution uses (see renamedProvider).
	Provider core.TensorFloat32Provider
	Weights  *core.WeightManager
	// Scale is the conditioning scale, 1.0 by default as in diffusers. A scale of
	// 0 turns the ControlNet off: the generation then equals one without it.
	Scale float32

	closer   io.Closer
	mu       sync.Mutex
	resolved *graphs.ControlNetWeights
}

// NewControlNetRunner wraps an open diffusers-layout ControlNet checkpoint. A nil
// provider yields a runner without weights (Resolve reports the missing tensors).
func NewControlNetRunner(base *core.BaseModelRunner, provider core.TensorFloat32Provider) *ControlNetRunner {
	c := &ControlNetRunner{Base: base, Scale: 1}
	if provider != nil {
		c.Provider = newRenamedProvider(provider)
	}
	c.Weights = core.NewWeightManagerWithProvider(base, c.Provider, nil)
	return c
}

// controlNetFiles are the checkpoint file names tried inside a ControlNet directory.
var controlNetFiles = []string{"diffusion_pytorch_model.safetensors", "model.safetensors"}

// LoadControlNet opens a diffusers-layout ControlNet checkpoint: a .safetensors
// file or a directory holding diffusion_pytorch_model.safetensors (or sharded
// safetensors). Pickle checkpoints (.bin/.ckpt) are not supported.
func LoadControlNet(base *core.BaseModelRunner, path string) (*ControlNetRunner, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("controlnet %q: %w", path, err)
	}
	var (
		provider core.TensorFloat32Provider
		closer   io.Closer
	)
	switch {
	case info.IsDir():
		file := ""
		for _, name := range controlNetFiles {
			if _, err := os.Stat(filepath.Join(path, name)); err == nil {
				file = filepath.Join(path, name)
				break
			}
		}
		if file != "" {
			r, err := safetensors.ParseFileWithDirectDisk(file, false)
			if err != nil {
				return nil, fmt.Errorf("controlnet %q: %w", file, err)
			}
			provider, closer = r, r
		} else {
			m, err := safetensors.ParseDir(path)
			if err != nil {
				return nil, fmt.Errorf("controlnet directory %q holds no safetensors checkpoint: %w", path, err)
			}
			provider, closer = m, m
		}
	case strings.HasSuffix(path, ".safetensors"):
		r, err := safetensors.ParseFileWithDirectDisk(path, false)
		if err != nil {
			return nil, fmt.Errorf("controlnet %q: %w", path, err)
		}
		provider, closer = r, r
	default:
		return nil, fmt.Errorf("controlnet %q: unsupported format (need a diffusers .safetensors file or a directory containing one)", path)
	}
	c := NewControlNetRunner(base, provider)
	c.closer = closer
	return c, nil
}

// requiredControlNetTensors are checked before resolving so that a wrong
// checkpoint is reported by the tensor it lacks.
var requiredControlNetTensors = []string{
	"input_blocks.0.0.weight",
	"time_embed.0.weight",
	"middle_block.0.in_layers.0.weight",
	"controlnet_cond_embedding.conv_in.weight",
	"controlnet_cond_embedding.conv_out.weight",
	"controlnet_down_blocks.0.weight",
	"controlnet_mid_block.weight",
}

// Resolve uploads (once) and returns the ControlNet weights in the form the
// graph builder consumes. Missing tensors and inconsistent shapes are reported
// by tensor name.
func (c *ControlNetRunner) Resolve() (*graphs.ControlNetWeights, error) {
	if c == nil {
		return nil, fmt.Errorf("controlnet: no ControlNet attached")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.resolved != nil {
		return c.resolved, nil
	}
	wm := c.Weights
	if wm == nil || c.Provider == nil {
		return nil, fmt.Errorf("controlnet: no checkpoint loaded")
	}
	for _, name := range requiredControlNetTensors {
		if !wm.HasWeight(name) {
			return nil, fmt.Errorf("controlnet: tensor %q not found (expected a diffusers ControlNetModel checkpoint)", name)
		}
	}

	enc := (&UNetDenoisingRunner{Weights: wm, Spec: model.PresetSD15()}).initPreResolved()
	cw := &graphs.ControlNetWeights{Enc: enc}

	hintNames := []string{"controlnet_cond_embedding.conv_in"}
	for i := 0; wm.HasWeight(fmt.Sprintf("controlnet_cond_embedding.blocks.%d.weight", i)); i++ {
		hintNames = append(hintNames, fmt.Sprintf("controlnet_cond_embedding.blocks.%d", i))
	}
	hintNames = append(hintNames, "controlnet_cond_embedding.conv_out")
	for i, name := range hintNames {
		w := wm.GetGPUWeight(name + ".weight")
		outC := wmChannelsOf(wm, name+".bias")
		wLen := wmChannelsOf(wm, name+".weight")
		if w == nil || outC == 0 || wLen%(outC*9) != 0 {
			return nil, fmt.Errorf("controlnet: tensor %q is not a 3x3 conv weight with a bias (%d weight values, %d output channels)", name+".weight", wLen, outC)
		}
		stride := 1
		if strings.Contains(name, ".blocks.") && i%2 == 0 {
			// blocks.0 keeps the resolution, blocks.1 halves it, ... (index i is shifted by conv_in).
			stride = 2
		}
		cw.Hint = append(cw.Hint, graphs.ControlHintConv{
			W: w, B: wm.GetOptionalGPUWeight(name + ".bias"),
			InC: wLen / (outC * 9), OutC: outC, Stride: stride,
			Activate: name != "controlnet_cond_embedding.conv_out",
		})
	}

	nSkips := len(enc.InputBlocks) + 1
	for i := 0; i < nSkips; i++ {
		name := fmt.Sprintf("controlnet_down_blocks.%d", i)
		w := wm.GetGPUWeight(name + ".weight")
		outC := wmChannelsOf(wm, name+".bias")
		if w == nil || outC == 0 {
			return nil, fmt.Errorf("controlnet: tensor %q not found; the U-Net encoder has %d skip connections", name+".weight", nSkips)
		}
		cw.ZeroW = append(cw.ZeroW, w)
		cw.ZeroB = append(cw.ZeroB, wm.GetOptionalGPUWeight(name+".bias"))
		cw.ZeroC = append(cw.ZeroC, outC)
	}
	cw.MidW, cw.MidB = wm.ResolveConv2D("controlnet_mid_block")
	if cw.MidW == nil {
		return nil, fmt.Errorf("controlnet: tensor %q not found", "controlnet_mid_block.weight")
	}
	c.resolved = cw
	return cw, nil
}

// PrepareControlHint turns a control image (CHW float32 in [0,1], e.g. from
// media/image.LoadImage) into the tensor the ControlNet consumes: RGB, resized
// to width x height (bicubic when the size differs) and still in [0,1] -- the
// diffusers pipeline neither normalizes the control image nor encodes it with
// the VAE. Single-channel images are replicated to RGB; an alpha channel is dropped.
func PrepareControlHint(img *mediaimage.ImageTensor, width, height int) (*mediaimage.ImageTensor, error) {
	if img == nil || len(img.Data) == 0 {
		return nil, fmt.Errorf("control hint image tensor is empty")
	}
	if width < 1 || height < 1 {
		return nil, fmt.Errorf("control hint target size %dx%d is invalid", width, height)
	}
	if img.Channels < 1 || img.Height < 1 || img.Width < 1 || len(img.Data) < img.Channels*img.Height*img.Width {
		return nil, fmt.Errorf("control hint tensor is inconsistent: %d channels, %dx%d, %d values", img.Channels, img.Width, img.Height, len(img.Data))
	}
	plane := img.Height * img.Width
	rgb := mediaimage.NewImageTensor(3, img.Height, img.Width)
	for ch := 0; ch < 3; ch++ {
		src := ch
		if img.Channels == 1 {
			src = 0
		} else if src >= img.Channels {
			return nil, fmt.Errorf("control hint needs 1 or at least 3 channels, got %d", img.Channels)
		}
		copy(rgb.Data[ch*plane:(ch+1)*plane], img.Data[src*plane:(src+1)*plane])
	}
	if img.Height == height && img.Width == width {
		return rgb, nil
	}
	return mediaimage.ResizeBicubic(rgb, height, width), nil
}

// Close frees the device weights and closes the checkpoint file.
func (c *ControlNetRunner) Close() error {
	if c == nil {
		return nil
	}
	if c.Weights != nil {
		c.Weights.Free()
	}
	c.mu.Lock()
	c.resolved = nil
	c.mu.Unlock()
	if c.closer != nil {
		err := c.closer.Close()
		c.closer = nil
		return err
	}
	return nil
}
