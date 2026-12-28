package gguf

// bosPreTokenizers are the gpt2-type pre-tokenizers whose sequences start with BOS when the file has no add_bos_token key (the defaults of llama.cpp).
var bosPreTokenizers = map[string]bool{
	"llama3": true, "llama-v3": true, "llama-bpe": true, "falcon3": true, "falcon-h1": true, "lfm2": true, "tekken": true, "pixtral": true, "chameleon": true,
}

// AddsBOS reports whether a sequence of the checkpoint starts with its BOS token: what tokenizer.ggml.add_bos_token says, and without that key the
// default of the tokenizer type (byte-level BPE models such as Qwen and SmolLM have none, SentencePiece models do).
func (r *Reader) AddsBOS() bool {
	if add, ok := r.GetMetadataBool("tokenizer.ggml.add_bos_token"); ok {
		return add
	}
	if model, _ := r.GetMetadataString("tokenizer.ggml.model"); model != "gpt2" {
		return true
	}
	pre, _ := r.GetMetadataString("tokenizer.ggml.pre")
	return bosPreTokenizers[pre]
}
