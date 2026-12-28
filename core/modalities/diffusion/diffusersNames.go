package diffusion

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/formats"
	"github.com/siherrmann/modelrunner/core/intconv"
)

// Tensor naming bridges for SD 1.5.
//
// The runners resolve weights by the original CompVis/ldm block names
// (input_blocks.N.M..., the layout of the GGUF checkpoints) with diffusers'
// inner layer names (transformer_blocks.0.attn1.to_q, ...). LoRA adapters and
// ControlNet checkpoints are published in the diffusers layout
// (down_blocks.I.resnets.J...) or, for LoRAs, in kohya's flattened form
// (lora_unet_down_blocks_0_resnets_0_conv1). The functions below translate both
// to the ldm names so one weight-resolution code path serves all of them.

var (
	reDownRes   = regexp.MustCompile(`^down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$`)
	reDownAttn  = regexp.MustCompile(`^down_blocks\.(\d+)\.attentions\.(\d+)\.(.+)$`)
	reDownSamp  = regexp.MustCompile(`^down_blocks\.(\d+)\.downsamplers\.0\.conv$`)
	reMidRes    = regexp.MustCompile(`^mid_block\.resnets\.(\d+)\.(.+)$`)
	reMidAttn   = regexp.MustCompile(`^mid_block\.attentions\.0\.(.+)$`)
	reUpRes     = regexp.MustCompile(`^up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$`)
	reUpAttn    = regexp.MustCompile(`^up_blocks\.(\d+)\.attentions\.(\d+)\.(.+)$`)
	reUpSamp    = regexp.MustCompile(`^up_blocks\.(\d+)\.upsamplers\.0\.conv$`)
	reEncLayer  = regexp.MustCompile(`^(?:text_model\.)?encoder\.layers\.(\d+)\.(self_attn\.(?:q_proj|k_proj|v_proj|out_proj)|mlp\.(?:fc1|fc2))$`)
	resnetInner = map[string]string{
		"norm1":         "in_layers.0",
		"conv1":         "in_layers.2",
		"time_emb_proj": "emb_layers.1",
		"norm2":         "out_layers.0",
		"conv2":         "out_layers.3",
		"conv_shortcut": "skip_connection",
	}
)

// textEncoderPrefix is where the SD 1.5 checkpoints keep the CLIP text model.
const textEncoderPrefix = "cond_stage_model.transformer."

// diffusersUNetToLDM translates a diffusers UNet2DConditionModel module path
// (without the .weight/.bias suffix, e.g. "down_blocks.1.resnets.0.conv1") to
// the candidate ldm module paths of the same layer ("input_blocks.4.0.in_layers.2").
// There is more than one candidate only where the layout depends on the
// checkpoint (the upsampler conv sits after the attention block when there is
// one). A path that is not a UNet module yields nil.
func diffusersUNetToLDM(path string) []string {
	inner := func(s string) string {
		head, tail, _ := strings.Cut(s, ".")
		if m, ok := resnetInner[head]; ok {
			if tail != "" {
				return m + "." + tail
			}
			return m
		}
		return s
	}
	atoi := func(s string) int { n, _ := strconv.Atoi(s); return n }

	switch path {
	case "conv_in":
		return []string{"input_blocks.0.0"}
	case "conv_out":
		return []string{"out.2"}
	case "conv_norm_out":
		return []string{"out.0"}
	case "time_embedding.linear_1":
		return []string{"time_embed.0"}
	case "time_embedding.linear_2":
		return []string{"time_embed.2"}
	}
	if m := reDownRes.FindStringSubmatch(path); m != nil {
		return []string{fmt.Sprintf("input_blocks.%d.0.%s", 3*atoi(m[1])+atoi(m[2])+1, inner(m[3]))}
	}
	if m := reDownAttn.FindStringSubmatch(path); m != nil {
		return []string{fmt.Sprintf("input_blocks.%d.1.%s", 3*atoi(m[1])+atoi(m[2])+1, m[3])}
	}
	if m := reDownSamp.FindStringSubmatch(path); m != nil {
		return []string{fmt.Sprintf("input_blocks.%d.0.op", 3*atoi(m[1])+3)}
	}
	if m := reMidRes.FindStringSubmatch(path); m != nil {
		return []string{fmt.Sprintf("middle_block.%d.%s", 2*atoi(m[1]), inner(m[2]))}
	}
	if m := reMidAttn.FindStringSubmatch(path); m != nil {
		return []string{"middle_block.1." + m[1]}
	}
	if m := reUpRes.FindStringSubmatch(path); m != nil {
		return []string{fmt.Sprintf("output_blocks.%d.0.%s", 3*atoi(m[1])+atoi(m[2]), inner(m[3]))}
	}
	if m := reUpAttn.FindStringSubmatch(path); m != nil {
		return []string{fmt.Sprintf("output_blocks.%d.1.%s", 3*atoi(m[1])+atoi(m[2]), m[3])}
	}
	if m := reUpSamp.FindStringSubmatch(path); m != nil {
		idx := 3*atoi(m[1]) + 2
		return []string{fmt.Sprintf("output_blocks.%d.2.conv", idx), fmt.Sprintf("output_blocks.%d.1.conv", idx)}
	}
	return nil
}

// kohyaCompounds are the underscore-containing words of the SD module names;
// kohyaModulePath keeps them intact while turning the other underscores into dots.
var kohyaCompounds = map[string]bool{
	"down_blocks": true, "up_blocks": true, "mid_block": true, "transformer_blocks": true,
	"proj_in": true, "proj_out": true, "time_emb_proj": true, "conv_shortcut": true,
	"to_q": true, "to_k": true, "to_v": true, "to_out": true,
	"text_model": true, "self_attn": true, "q_proj": true, "k_proj": true, "v_proj": true, "out_proj": true,
	"input_blocks": true, "middle_block": true, "output_blocks": true, "time_embed": true,
	"in_layers": true, "out_layers": true, "emb_layers": true, "skip_connection": true,
	"conv_in": true, "conv_out": true, "conv_norm_out": true, "time_embedding": true,
	"linear_1": true, "linear_2": true,
}

// kohyaModulePath turns kohya's flattened module name
// ("down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q") into the dotted
// path ("down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q").
func kohyaModulePath(s string) string {
	parts := strings.Split(s, "_")
	var out []string
	for i := 0; i < len(parts); {
		matched := false
		for n := 3; n >= 2 && !matched; n-- {
			if i+n <= len(parts) && kohyaCompounds[strings.Join(parts[i:i+n], "_")] {
				out = append(out, strings.Join(parts[i:i+n], "_"))
				i += n
				matched = true
			}
		}
		if !matched {
			out = append(out, parts[i])
			i++
		}
	}
	return strings.Join(out, ".")
}

// loraKey is one tensor of a LoRA adapter file after name parsing.
type loraKey struct {
	// Module is the canonical module path: "unet.<diffusers path>",
	// "text_encoder.<path>" or, for adapters this code cannot place, the name
	// without the lora suffix.
	Module string
	// Kind is "down" (A), "up" (B) or "alpha".
	Kind string
}

// parseLoRAKey splits a LoRA tensor name into module and kind. It understands
// kohya ("lora_unet_<flattened>.lora_down.weight", ".lora_up.weight", ".alpha")
// and diffusers/peft ("unet.<path>.lora_A.weight", ".lora_B.weight", also
// ".lora_down/.lora_up") names. ok is false for tensors that are no LoRA tensors.
func parseLoRAKey(name string) (loraKey, bool) {
	suffixes := []struct{ suffix, kind string }{
		{".lora_down.weight", "down"}, {".lora_A.weight", "down"}, {".lora_a.weight", "down"},
		{".lora_up.weight", "up"}, {".lora_B.weight", "up"}, {".lora_b.weight", "up"},
		{".alpha", "alpha"},
	}
	for _, s := range suffixes {
		base, ok := strings.CutSuffix(name, s.suffix)
		if !ok || base == "" {
			continue
		}
		switch {
		case strings.HasPrefix(base, "lora_unet_"):
			base = "unet." + kohyaModulePath(strings.TrimPrefix(base, "lora_unet_"))
		case strings.HasPrefix(base, "lora_te_"):
			base = "text_encoder." + kohyaModulePath(strings.TrimPrefix(base, "lora_te_"))
		case strings.HasPrefix(base, "base_model.model."):
			base = strings.TrimPrefix(base, "base_model.model.")
		}
		return loraKey{Module: base, Kind: s.kind}, true
	}
	return loraKey{}, false
}

// loraTargets maps a canonical LoRA module to the weight tensor names the
// runners resolve ("<ldm path>.weight"), and says which model the module
// belongs to ("unet" or "text_encoder"). More than one name is returned where the
// layout is checkpoint dependent; the caller takes the first one present.
func loraTargets(module string) (part string, names []string, err error) {
	switch {
	case strings.HasPrefix(module, "unet."):
		path := strings.TrimPrefix(module, "unet.")
		if cands := diffusersUNetToLDM(path); cands != nil {
			for _, c := range cands {
				names = append(names, c+".weight")
			}
			return "unet", names, nil
		}
		head, _, _ := strings.Cut(path, ".")
		switch head {
		case "input_blocks", "middle_block", "output_blocks", "time_embed", "out":
			return "unet", []string{path + ".weight"}, nil
		}
		return "", nil, fmt.Errorf("LoRA module %q is not an SD 1.5 UNet layer", module)
	case strings.HasPrefix(module, "text_encoder."):
		path := strings.TrimPrefix(module, "text_encoder.")
		if m := reEncLayer.FindStringSubmatch(path); m != nil {
			return "text_encoder", []string{textEncoderPrefix + "text_model.encoder.layers." + m[1] + "." + m[2] + ".weight"}, nil
		}
		return "", nil, fmt.Errorf("LoRA module %q is not a CLIP attention/MLP projection of the SD 1.5 text encoder", module)
	}
	return "", nil, fmt.Errorf("LoRA module %q has no unet./text_encoder. prefix: only SD 1.5 adapters are supported", module)
}

// renamedProvider exposes the tensors of a diffusers-layout checkpoint under
// the ldm names the runners resolve. Tensors whose name has no ldm counterpart
// (controlnet_*) keep their own name.
type renamedProvider struct {
	inner core.TensorFloat32Provider
	// toOrig maps a runner-facing name to the name in the inner provider.
	toOrig map[string]string
	names  []string
}

// newRenamedProvider scans inner and builds the name map of a U-Net checkpoint.
func newRenamedProvider(inner core.TensorFloat32Provider) *renamedProvider {
	return newMappedProvider(inner, func(n string) string {
		if dot := strings.LastIndex(n, "."); dot > 0 {
			if cands := diffusersUNetToLDM(n[:dot]); len(cands) > 0 {
				return cands[0] + n[dot:]
			}
		}
		return n
	})
}

// newVAERenamedProvider exposes a diffusers AutoencoderKL checkpoint under the
// first_stage_model.* names of the ldm layout the VAE decoder resolves.
func newVAERenamedProvider(inner core.TensorFloat32Provider) *renamedProvider {
	return newMappedProvider(inner, diffusersVAEToLDM)
}

// newMappedProvider scans inner and exposes every tensor under mapName(name).
func newMappedProvider(inner core.TensorFloat32Provider, mapName func(string) string) *renamedProvider {
	p := &renamedProvider{inner: inner, toOrig: map[string]string{}}
	for _, n := range inner.TensorNames() {
		mapped := mapName(n)
		p.toOrig[mapped] = n
		p.names = append(p.names, mapped)
	}
	return p
}

// HasTensor reports whether the (renamed) tensor exists.
func (p *renamedProvider) HasTensor(name string) bool {
	_, ok := p.toOrig[name]
	return ok
}

// TensorNames lists the renamed tensor names.
func (p *renamedProvider) TensorNames() []string { return p.names }

// GetTensorFloat32 reads the tensor behind a renamed name.
func (p *renamedProvider) GetTensorFloat32(name string) ([]float32, error) {
	orig, ok := p.toOrig[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q not found", name)
	}
	return p.inner.GetTensorFloat32(orig)
}

// tensorDims returns the shape of a tensor when the provider knows it.
func tensorDims(p core.TensorFloat32Provider, name string) ([]int, bool) {
	ip, ok := p.(interface {
		GetTensorInfo(string) (formats.TensorInfo, bool)
	})
	if !ok {
		return nil, false
	}
	info, ok := ip.GetTensorInfo(name)
	if !ok {
		return nil, false
	}
	dims := make([]int, len(info.Dims))
	for i, d := range info.Dims {
		dims[i] = intconv.To[int](d)
	}
	return dims, true
}

// GetTensorInfo reports the shape of the tensor behind a renamed name when the
// inner provider knows it.
func (p *renamedProvider) GetTensorInfo(name string) (formats.TensorInfo, bool) {
	orig, ok := p.toOrig[name]
	if !ok {
		return formats.TensorInfo{}, false
	}
	ip, ok := p.inner.(interface {
		GetTensorInfo(string) (formats.TensorInfo, bool)
	})
	if !ok {
		return formats.TensorInfo{}, false
	}
	return ip.GetTensorInfo(orig)
}

var (
	reVAEMidRes  = regexp.MustCompile(`^decoder\.mid_block\.resnets\.(\d+)\.(.+)$`)
	reVAEMidAttn = regexp.MustCompile(`^decoder\.mid_block\.attentions\.0\.(.+)$`)
	reVAEUpRes   = regexp.MustCompile(`^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$`)
	reVAEUpSamp  = regexp.MustCompile(`^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.conv\.(.+)$`)
	vaeAttnInner = map[string]string{"group_norm": "norm", "to_q": "q", "to_k": "k", "to_v": "v"}
)

// vaeUpStages is the number of decoder up blocks of the AutoencoderKL used by
// SD 1.5 and SDXL; the ldm layout numbers them in reverse (up.3 is the first).
const vaeUpStages = 4

// diffusersVAEToLDM translates the name of a diffusers AutoencoderKL decoder
// tensor ("decoder.up_blocks.0.resnets.1.conv1.weight") to the first_stage_model
// name the VAE decoder resolves ("first_stage_model.decoder.up.3.block.1.conv1.weight").
// Names that are not decoder tensors are returned unchanged.
func diffusersVAEToLDM(name string) string {
	const fs = "first_stage_model."
	atoi := func(s string) int { n, _ := strconv.Atoi(s); return n }
	switch {
	case strings.HasPrefix(name, "post_quant_conv."):
		return fs + name
	case strings.HasPrefix(name, "decoder.conv_in."), strings.HasPrefix(name, "decoder.conv_out."):
		return fs + name
	case strings.HasPrefix(name, "decoder.conv_norm_out."):
		return fs + "decoder.norm_out." + strings.TrimPrefix(name, "decoder.conv_norm_out.")
	}
	if m := reVAEMidRes.FindStringSubmatch(name); m != nil {
		return fmt.Sprintf("%sdecoder.mid.block_%d.%s", fs, atoi(m[1])+1, vaeResnetInner(m[2]))
	}
	if m := reVAEMidAttn.FindStringSubmatch(name); m != nil {
		head, tail, _ := strings.Cut(m[1], ".")
		key := head
		if head == "to_out" {
			// to_out.0.weight -> proj_out.weight
			key, tail = "proj_out", strings.TrimPrefix(tail, "0.")
		} else if mapped, ok := vaeAttnInner[head]; ok {
			key = mapped
		}
		return fmt.Sprintf("%sdecoder.mid.attn_1.%s.%s", fs, key, tail)
	}
	if m := reVAEUpRes.FindStringSubmatch(name); m != nil {
		return fmt.Sprintf("%sdecoder.up.%d.block.%d.%s", fs, vaeUpStages-1-atoi(m[1]), atoi(m[2]), vaeResnetInner(m[3]))
	}
	if m := reVAEUpSamp.FindStringSubmatch(name); m != nil {
		return fmt.Sprintf("%sdecoder.up.%d.upsample.conv.%s", fs, vaeUpStages-1-atoi(m[1]), m[2])
	}
	return name
}

// vaeResnetInner renames the diffusers conv_shortcut of a VAE resnet to the ldm nin_shortcut.
func vaeResnetInner(s string) string {
	if strings.HasPrefix(s, "conv_shortcut.") {
		return "nin_shortcut." + strings.TrimPrefix(s, "conv_shortcut.")
	}
	return s
}
