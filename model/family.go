// Package model holds the objects of modelrunner's API and the data types the
// engines share. The API objects are the models, their results and the memory
// resources (model.go, completion.go, ..., principal.go): each carries the
// validator tags of its actions (validate.go). The engine types are the
// checkpoint shapes: the enums that name an architecture family and its
// norm/activation/positional conventions, the per-component specs (UNet, VAE,
// CLIP, DiT, vision tower, audio encoder), the assembled ModelSpec, the
// per-block weight-pointer structs, the built-in presets, and the training
// options and results.
//
// Nothing here imports core or a modality: model is the leaf the API and the
// engines share.
package model

const (
	FAMILY_LLM       Family = "llm"       // TODO: add info
	FAMILY_DIFFUSION Family = "diffusion" // TODO: add info
	FAMILY_VLM       Family = "vlm"       // TODO: add info
	FAMILY_AUDIO     Family = "audio"     // TODO: add info
	FAMILY_RERANK    Family = "rerank"    // TODO: add info
	FAMILY_EMBEDDING Family = "embedding" // TODO: add info
	// FamilyExtraction names bidirectional-encoder models purpose-built for
	// information extraction (e.g. GLiNER-style span/relation scoring), as
	// opposed to a FamilyLLM checkpoint doing extraction via prompting.
	FAMILY_EXTRACTION        Family       = "extraction"       // TODO: add info
	NORM_LAYER_NORM          NormType     = "layernorm"        // TODO: add info
	NORM_RMS_NORM            NormType     = "rmsnorm"          // TODO: add info
	NORM_GROUP_NORM          NormType     = "groupnorm"        // TODO: add info
	NORM_ADA_LAYER_NORM      NormType     = "adalayernorm"     // TODO: add info
	NORM_ADA_LAYER_NORM_ZERO NormType     = "adalayernormzero" // TODO: add info
	ACT_GELU                 ActType      = "gelu"             // TODO: add info
	ACT_GELU_TANH            ActType      = "gelu_tanh"        // TODO: add info
	ACT_SI_LU                ActType      = "silu"             // TODO: add info
	ACT_SWI_GLU              ActType      = "swiglu"           // TODO: add info
	ACT_GE_GLU               ActType      = "geglu"            // TODO: add info
	POS_EMBED_NONE           PosEmbedType = "none"             // TODO: add info
	POS_EMBED_RO_PE_1_D      PosEmbedType = "rope_1d"          // TODO: add info
	POS_EMBED_RO_PE_2_D      PosEmbedType = "rope_2d"          // TODO: add info
	POS_EMBED_RO_PE_3_D      PosEmbedType = "rope_3d"          // TODO: add info
	POS_EMBED_LEARNED        PosEmbedType = "learned"          // TODO: add info
	POS_EMBED_SINUSOIDAL     PosEmbedType = "sinusoidal"       // TODO: add info
)

type Family string

// NormType represents normalization layer types.
type NormType string

// ActType represents activation function types.
type ActType string

// PosEmbedType represents position embedding strategies.
type PosEmbedType string
