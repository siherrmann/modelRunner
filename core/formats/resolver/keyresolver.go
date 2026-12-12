package resolver

import (
	"fmt"
	"regexp"
	"strings"
	"sync"
)

// TensorKeyProvider is an interface implemented by tensor containers (e.g., GGUF reader, ONNX extractor, Safetensors parser/multi-reader).
type TensorKeyProvider interface {
	HasTensor(name string) bool
	TensorNames() []string
}

// Resolver manages format-agnostic tensor key resolution across model formats.
type Resolver struct {
	provider         TensorKeyProvider
	aliasTable       map[string][]string
	compiledPatterns map[string]*regexp.Regexp
	cache            map[string]string
	mu               sync.RWMutex
}

// TODO: add comment
func NewResolver(provider TensorKeyProvider) *Resolver {
	r := &Resolver{
		provider:         provider,
		aliasTable:       make(map[string][]string),
		compiledPatterns: make(map[string]*regexp.Regexp),
		cache:            make(map[string]string),
	}
	r.registerDefaultAliases()
	return r
}

// TODO: add comment
func (r *Resolver) registerDefaultAliases() {
	r.aliasTable["conv_in.weight"] = []string{
		"model.diffusion_model.input_blocks.0.0.weight",
		"input_blocks.0.0.weight",
		"diffusion_model.input_blocks.0.0.weight",
		"conv_in.weight",
	}
	r.aliasTable["conv_in.bias"] = []string{
		"model.diffusion_model.input_blocks.0.0.bias",
		"input_blocks.0.0.bias",
		"diffusion_model.input_blocks.0.0.bias",
		"conv_in.bias",
	}
	r.aliasTable["conv_out.weight"] = []string{
		"model.diffusion_model.out.2.weight",
		"out.2.weight",
		"diffusion_model.out.2.weight",
		"conv_out.weight",
	}
	r.aliasTable["conv_out.bias"] = []string{
		"model.diffusion_model.out.2.bias",
		"out.2.bias",
		"diffusion_model.out.2.bias",
		"conv_out.bias",
	}

	r.aliasTable["unet.down.attn1.to_q"] = []string{
		"model.diffusion_model.input_blocks.%d.%d.transformer_blocks.%d.attn1.to_q.weight",
		"diffusion_model.input_blocks.%d.%d.1.attn1.to_q.weight",
		"input_blocks.%d.%d.transformer_blocks.%d.attn1.to_q.weight",
		"down_blocks.%d.attentions.%d.transformer_blocks.%d.attn1.to_q.weight",
	}

	r.aliasTable["llm.attn_q"] = []string{
		"blk.%d.attn_q.weight",
		"model.layers.%d.self_attn.q_proj.weight",
		"layers.%d.attention.wq.weight",
		"transformer.h.%d.attn.q_proj.weight",
	}
	r.aliasTable["llm.attn_k"] = []string{
		"blk.%d.attn_k.weight",
		"model.layers.%d.self_attn.k_proj.weight",
		"layers.%d.attention.wk.weight",
		"transformer.h.%d.attn.k_proj.weight",
	}
	r.aliasTable["llm.attn_v"] = []string{
		"blk.%d.attn_v.weight",
		"model.layers.%d.self_attn.v_proj.weight",
		"layers.%d.attention.wv.weight",
		"transformer.h.%d.attn.v_proj.weight",
	}
	r.aliasTable["llm.attn_output"] = []string{
		"blk.%d.attn_output.weight",
		"model.layers.%d.self_attn.o_proj.weight",
		"layers.%d.attention.wo.weight",
		"transformer.h.%d.attn.out_proj.weight",
	}
	r.aliasTable["llm.token_embd"] = []string{
		"token_embd.weight",
		"model.embed_tokens.weight",
		"embed_tokens.weight",
		"word_embeddings.weight",
		"transformer.wte.weight",
	}
	r.aliasTable["llm.output_norm"] = []string{
		"output_norm.weight",
		"model.norm.weight",
		"norm.weight",
		"transformer.ln_f.weight",
	}
	r.aliasTable["llm.output_head"] = []string{
		"output.weight",
		"lm_head.weight",
	}

	r.aliasTable["clip.layer.q_proj"] = []string{
		"cond_stage_model.transformer.text_model.encoder.layers.%d.self_attn.q_proj.weight",
		"text_encoders.clip_l.transformer.resblocks.%d.attn.q_proj.weight",
		"encoder.layers.%d.self_attn.q_proj.weight",
		"resblocks.%d.attn.q_proj.weight",
		"text_model.encoder.layers.%d.self_attn.q_proj.weight",
	}

	r.aliasTable["flux.double_blocks"] = []string{
		"double_blocks.%d.img_attn.qkv.weight",
		"model.diffusion_model.double_blocks.%d.img_attn.qkv.weight",
	}
	r.aliasTable["flux.single_blocks"] = []string{
		"single_blocks.%d.linear1.weight",
		"model.diffusion_model.single_blocks.%d.linear1.weight",
	}

	r.aliasTable["vae.decoder.conv_in"] = []string{
		"decoder.conv_in.weight",
		"first_stage_model.decoder.conv_in.weight",
		"vae.decoder.conv_in.weight",
	}
	r.aliasTable["vae.decoder.conv_out"] = []string{
		"decoder.conv_out.weight",
		"first_stage_model.decoder.conv_out.weight",
		"vae.decoder.conv_out.weight",
	}

	r.aliasTable["audio.subsampling.conv"] = []string{
		"encoder.pre_encode.conv.weight",
		"pre_encode.conv.weight",
		"subsampling.conv.weight",
	}
	r.aliasTable["audio.encoder.block"] = []string{
		"encoder.layers.%d.feed_forward1.linear1.weight",
		"encoder.layers.%d.self_attn.qkv.weight",
		"layers.%d.conv.depthwise.weight",
	}
	r.aliasTable["audio.ctc.decoder"] = []string{
		"decoder.decoder_layers.0.weight",
		"decoder.weight",
		"ctc.decoder.weight",
	}
}

// TODO: add comment
func (r *Resolver) ResolveKey(key string) string {
	r.mu.RLock()
	if cached, ok := r.cache[key]; ok {
		r.mu.RUnlock()
		return cached
	}
	r.mu.RUnlock()

	r.mu.Lock()
	defer r.mu.Unlock()

	if templates, ok := r.aliasTable[key]; ok {
		for _, tmpl := range templates {
			if r.provider != nil && r.provider.HasTensor(tmpl) {
				r.cache[key] = tmpl
				return tmpl
			}
		}
	}

	if r.provider != nil && r.provider.HasTensor(key) {
		r.cache[key] = key
		return key
	}

	r.cache[key] = key
	return key
}

// TODO: add comment
func (r *Resolver) ResolveIndexed(pattern string, index int) string {
	key := fmt.Sprintf("%s#%d", pattern, index)
	r.mu.RLock()
	if cached, ok := r.cache[key]; ok {
		r.mu.RUnlock()
		return cached
	}
	r.mu.RUnlock()

	r.mu.Lock()
	defer r.mu.Unlock()

	if templates, ok := r.aliasTable[pattern]; ok {
		for _, tmpl := range templates {
			cand := formatIndexed(tmpl, index)
			if r.provider != nil && r.provider.HasTensor(cand) {
				r.cache[key] = cand
				return cand
			}
		}
	}

	cand := formatIndexed(pattern, index)
	if r.provider != nil && r.provider.HasTensor(cand) {
		r.cache[key] = cand
		return cand
	}

	if r.provider != nil {
		allNames := r.provider.TensorNames()
		re, ok := r.compiledPatterns[pattern]
		if !ok {
			patternStr := strings.ReplaceAll(regexp.QuoteMeta(pattern), "%d", "(\\d+)")
			var err error
			re, err = regexp.Compile("(?i)" + patternStr)
			if err == nil {
				r.compiledPatterns[pattern] = re
			}
		}
		if re != nil {
			for _, name := range allNames {
				if re.MatchString(name) {
					r.cache[key] = name
					return name
				}
			}
		}
	}

	r.cache[key] = cand
	return cand
}

// TODO: add comment
func (r *Resolver) DetectArchitecture() string {
	if r.provider == nil {
		return "unknown"
	}
	names := r.provider.TensorNames()
	for _, n := range names {
		if strings.Contains(n, "pre_encode") || strings.Contains(n, "fastconformer") || strings.Contains(n, "conformer") || strings.Contains(n, "decoder.decoder_layers") {
			return "audio_fastconformer"
		}
		if strings.Contains(n, "double_blocks") || strings.Contains(n, "single_blocks") {
			return "flux_mmdit"
		}
		if strings.Contains(n, "input_blocks") || strings.Contains(n, "middle_block") || strings.Contains(n, "output_blocks") || strings.Contains(n, "down_blocks") {
			return "sd_unet"
		}
		if strings.Contains(n, "blk.0") || strings.Contains(n, "model.layers") || strings.Contains(n, "transformer.h.") {
			return "llm_transformer"
		}
		if strings.Contains(n, "first_stage_model") || strings.Contains(n, "decoder.conv_in") || strings.Contains(n, "post_quant_conv") {
			return "sd_vae"
		}
		if strings.Contains(n, "cond_stage_model") || strings.Contains(n, "text_model.encoder") || strings.Contains(n, "text_encoders") {
			return "clip_vit"
		}
		if strings.Contains(n, "vision_model") || strings.Contains(n, "modality_projection") {
			return "vlm_siglip"
		}
	}
	return "unknown"
}

// TODO: add comment
func (r *Resolver) FindSimilarKeys(key string, limit int) []string {
	if r.provider == nil {
		return nil
	}
	if limit <= 0 {
		limit = 10
	}
	parts := strings.Split(strings.ToLower(key), ".")
	lastPart := parts[len(parts)-1]

	var matches []string
	seen := make(map[string]bool)

	for _, name := range r.provider.TensorNames() {
		lowerName := strings.ToLower(name)
		if strings.Contains(lowerName, lastPart) {
			if !seen[name] {
				seen[name] = true
				matches = append(matches, name)
				if len(matches) >= limit {
					return matches
				}
			}
		}
	}
	return matches
}

// TODO: add comment
func (r *Resolver) ResolveRequiredKey(key string) (string, error) {
	resolved := r.ResolveKey(key)
	if r.provider != nil && !r.provider.HasTensor(resolved) {
		similar := r.FindSimilarKeys(key, 8)
		return "", fmt.Errorf("required tensor key %q (resolved as %q) not found in model header directory. Similar keys present: %v", key, resolved, similar)
	}
	return resolved, nil
}

// formatIndexed substitutes index for the %d placeholder in tmpl. Templates
// without a placeholder (plain tensor names) are returned unchanged instead of
// being passed to Sprintf, which would append a "%!(EXTRA int=N)" suffix.
func formatIndexed(tmpl string, index int) string {
	if !strings.Contains(tmpl, "%d") {
		return tmpl
	}
	return fmt.Sprintf(tmpl, index)
}
