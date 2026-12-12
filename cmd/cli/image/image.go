// Package image is the image resource of the command line: create image
// generates an image with a diffusion model and writes it as a PNG.
package image

import (
	"bytes"
	"context"
	"fmt"
	"image/png"
	"strconv"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Image is an image as the command prints it: the generation with the file
// its PNG was written to and its real size; the PNG itself stays in the file.
type Image struct {
	model.Image
	Out string `json:"out"`
}

// Columns are the columns of the table.
func (i *Image) Columns() []string { return []string{"out", "width", "height", "seed", "prompt"} }

// Rows are the one row of the image.
func (i *Image) Rows() [][]string {
	return [][]string{{i.Out, strconv.Itoa(i.Width), strconv.Itoa(i.Height), strconv.FormatInt(i.Seed, 10), i.Prompt}}
}

// Keys are the file the image was written to.
func (i *Image) Keys() []string { return []string{i.Out} }

// Resource is the commands of the image resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_IMAGE}
	var (
		in           model.Image
		controlScale float32
		out          string
		flags        *pflag.FlagSet
	)
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "image",
		Short: "Generate an image with a diffusion model",
		Long: "Loads a diffusion checkpoint (an SD 1.5 GGUF or safetensors file, or a diffusers SDXL or FLUX folder) " +
			"and generates the image of --prompt into the PNG file --out; the denoising steps are reported on stderr. " +
			"A size, step count or guidance of 0 takes the default of the checkpoint. --scheduler, --negative on SD 1.5, " +
			"--controlnet with --control-image and --adapter are SD 1.5 options; FLUX takes no guidance or negative prompt.",
		Example: cli.Self + " create image --model ./v1-5-pruned_Q8_0.gguf --prompt \"a lighthouse at dusk\" --out lighthouse.png\n" +
			cli.Self + " create image --model ./sd15.gguf --controlnet ./canny --control-image edges.png --prompt \"a house\" -o json",
		Flags: func(f *pflag.FlagSet) {
			flags = f
			cli.ModelFlags(f, &m)
			f.StringVar(&m.ControlNet, "controlnet", "", "a ControlNet checkpoint (diffusers .safetensors file or folder, SD 1.5) the generation is conditioned with")
			f.StringVar(&in.Prompt, "prompt", "", "what to draw")
			_ = cobra.MarkFlagRequired(f, "prompt") // fails only for a flag not registered
			f.StringVar(&in.Negative, "negative", "", "what to keep out of the image (SDXL without one conditions the unconditional branch on zeros)")
			f.IntVar(&in.Width, "width", 0, "the width in pixels (0: the native size of the checkpoint)")
			f.IntVar(&in.Height, "height", 0, "the height in pixels (0: the native size of the checkpoint)")
			f.IntVar(&in.Steps, "steps", 0, "the denoising steps (0: the default of the checkpoint)")
			f.Float32Var(&in.GuidanceScale, "guidance", 0, "the classifier-free guidance scale (0: the default)")
			f.Int64Var(&in.Seed, "seed", 0, "the seed of the initial noise")
			f.StringVar(&in.Scheduler, "scheduler", "", "the noise scheduler of SD 1.5: ddim, euler, dpm_solver (default euler)")
			f.StringVar(&in.ControlImage, "control-image", "", "the hint image of the ControlNet (a canny edge map, ...), resized to the output size")
			f.Float32Var(&controlScale, "control-scale", 1, "the strength of the ControlNet (0 disables it; default: the ControlNet's own)")
			f.StringVar(&out, "out", "output.png", "the PNG file the image is written to")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			if out == "" {
				return nil, fmt.Errorf("%w: --out names the PNG file of the image", model.ErrInvalid)
			}
			if flags.Changed("control-scale") {
				in.ControlScale = &controlScale
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			in.Model = id
			img, err := api.CreateImage(ctx, &in, func(s model.ImageStep) {
				fmt.Fprintf(c.Err, "step %d/%d\n", s.Step, s.Steps)
			})
			if err != nil {
				return nil, err
			}
			return written(img, out)
		},
	}}
}

// written writes the PNG of img to out and returns the image as the command
// prints it: its real size read from the PNG and without the PNG.
func written(img *model.Image, out string) (*Image, error) {
	cfg, err := png.DecodeConfig(bytes.NewReader(img.PNG))
	if err != nil {
		return nil, fmt.Errorf("the image is no PNG: %w", err)
	}
	if err := cli.WriteFile(out, img.PNG); err != nil {
		return nil, err
	}
	res := &Image{Image: *img, Out: out}
	res.PNG = nil
	res.Width, res.Height = cfg.Width, cfg.Height
	return res, nil
}
