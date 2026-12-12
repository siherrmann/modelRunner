package model

// The kinds of Model.Kind: what a model creates, the result resource it
// runs for.
const (
	// KIND_COMPLETION is a language model (GGUF or safetensors); with Projector
	// set, a vision-language model that also reads images and audio.
	KIND_COMPLETION = "completion"
	// KIND_IMAGE is a text-to-image diffusion checkpoint (Stable Diffusion,
	// SDXL, FLUX, DiT).
	KIND_IMAGE = "image"
	// KIND_TRANSCRIPTION is a speech recognition checkpoint.
	KIND_TRANSCRIPTION = "transcription"
	// KIND_SPEECH is a text-to-speech checkpoint folder with its voices.
	KIND_SPEECH = "speech"
	// KIND_EMBEDDING is an embedding checkpoint (BERT family, EmbeddingGemma).
	KIND_EMBEDDING = "embedding"
	// KIND_RANKING is a cross-encoder: it ranks documents against a query and
	// classifies single texts.
	KIND_RANKING = "ranking"
	// KIND_EXTRACTION is a zero-shot entity extraction checkpoint (GLiNER),
	// with RelationPath a relation extraction checkpoint (GLiREL) beside it.
	KIND_EXTRACTION = "extraction"
	// KIND_SEGMENTATION is a sentence segmentation checkpoint (SaT).
	KIND_SEGMENTATION = "segmentation"
	// KIND_PREDICTION is a tabular model trained with CreatePredictor.
	KIND_PREDICTION = "prediction"
	// KIND_ADAPTER is a language model opened for training: it trains,
	// evaluates and benchmarks low-rank adapters and scores choices.
	KIND_ADAPTER = "adapter"
)

// Model is a loaded model: CreateModel loads the checkpoint at Path and every
// call that runs it names its ID. Get and List fill the state below Status.
//
// Validation tags: cre (load the model), upd (change what can change without
// a reload: the adapter of a completion, image or adapter model).
//
// Parameters:
//   - ID: the key of the model ("" on create: the base name of Path).
//   - Kind: what the model creates (KIND_COMPLETION, ...).
//   - Path: the checkpoint file or folder.
//   - Projector (completion): the multimodal projector GGUF (mmproj) of a
//     vision-language model; its projector type picks the pipeline.
//   - RelationPath (extraction): a GLiREL checkpoint for the relations; without
//     it relations come from GLiNER's own relation prompting.
//   - ControlNet (image): a ControlNet checkpoint the generations are
//     conditioned with.
//   - Adapter, AdapterScale (completion, image, adapter): the low-rank adapter
//     file the model runs with and its strength (0 = 1); an empty Adapter on
//     update removes it.
//   - WeightQuant (completion): "q4_k" quantizes a full-precision checkpoint on
//     load; empty keeps the format as stored.
//   - KVQuant (completion): the format of the KV cache ("q8_0" when empty).
//   - PinnedRatio (completion): the share of rows pinned on the device (0: none).
//   - ContextLength, KVBudgetBytes, MaxBatch (completion): the context window
//     of one sequence (0: the largest the budget allows), the KV cache budget
//     (0: derived from the device) and how many sequences share it.
//   - LoRARank, LoRATargets, LoRAMinLayer (completion): an adapter branch of
//     that rank compiled into the model, on these projections from this layer,
//     so adapters can be swapped without a reload (0: none).
//   - BlockSize, BlockSteps (completion): how a block-diffusion checkpoint
//     (model type a2d-*) decodes: the block length it was trained with (32 for
//     dLLM's BD3LM models, at most 64) and the denoising passes per block. The
//     checkpoint stores neither, so both are required for one and must be 0
//     for any other checkpoint.
//   - Name, Quant, Sampling, PromptAddendum: the display name, the badge text,
//     the default sampling and the lines a host adds to every prompt; the
//     catalogue of modelmanager carries them.
type Model struct {
	ID           string  `json:"id" upd:"min1"`
	Kind         string  `json:"kind" cre:"frmcompletion,image,transcription,speech,embedding,ranking,extraction,segmentation,prediction,adapter"`
	Path         string  `json:"path" cre:"min1"`
	Projector    string  `json:"projector,omitempty"`
	RelationPath string  `json:"relationPath,omitempty"`
	ControlNet   string  `json:"controlNet,omitempty"`
	Adapter      string  `json:"adapter,omitempty" upd:"-"`
	AdapterScale float32 `json:"adapterScale,omitempty" cre:"min0" upd:"min0"`

	WeightQuant   string   `json:"weightQuant,omitempty" cre:"max0 || frmq4_k"`
	KVQuant       string   `json:"kvQuant,omitempty" cre:"max0 || frmfp32,q8_0,q4_0,q4_1"`
	PinnedRatio   float64  `json:"pinnedRatio,omitempty" cre:"min0"`
	ContextLength int      `json:"contextLength,omitempty" cre:"min0"`
	KVBudgetBytes int64    `json:"kvBudgetBytes,omitempty" cre:"min0"`
	MaxBatch      int      `json:"maxBatch,omitempty" cre:"min0"`
	LoRARank      int      `json:"loraRank,omitempty" cre:"min0"`
	LoRATargets   []string `json:"loraTargets,omitempty"`
	LoRAMinLayer  int      `json:"loraMinLayer,omitempty" cre:"min0"`
	BlockSize     int      `json:"blockSize,omitempty" cre:"min0 && max64"`
	BlockSteps    int      `json:"blockSteps,omitempty" cre:"min0"`

	Name           string    `json:"name,omitempty"`
	Quant          string    `json:"quant,omitempty"`
	Sampling       *Sampling `json:"sampling,omitempty"`
	PromptAddendum string    `json:"promptAddendum,omitempty"`

	// Status
	Architecture string `json:"architecture,omitempty"`
	Active       bool   `json:"active,omitempty"`
	Default      bool   `json:"default,omitempty"`
	Loading      bool   `json:"loading,omitempty"`
	Err          string `json:"err,omitempty"`
}

// ModelFilter narrows ListModel.
//
// Validation tags: lst (list).
//
// Parameters:
//   - Kind: only the models of this kind ("" = all).
//   - Active: only the active model of a catalogue.
type ModelFilter struct {
	Kind   string `json:"kind,omitempty" lst:"max0 || frmcompletion,image,transcription,speech,embedding,ranking,extraction,segmentation,prediction,adapter"`
	Active bool   `json:"active,omitempty"`
}

// Sampling is how a completion picks its tokens.
//
// Parameters:
//   - Temperature: 0 decodes greedily.
//   - TopK, TopP, MinP: restrict the candidates (0 disables each).
//   - RepetitionPenalty, FrequencyPenalty, PresencePenalty: penalise tokens
//     already written (1, 0 and 0 disable them).
//   - Seed: makes a sampled completion reproducible.
type Sampling struct {
	Temperature       float32 `json:"temperature"`
	TopK              int     `json:"topK,omitempty"`
	TopP              float32 `json:"topP,omitempty"`
	MinP              float32 `json:"minP,omitempty"`
	RepetitionPenalty float32 `json:"repetitionPenalty,omitempty"`
	FrequencyPenalty  float32 `json:"frequencyPenalty,omitempty"`
	PresencePenalty   float32 `json:"presencePenalty,omitempty"`
	Seed              int64   `json:"seed,omitempty"`
}
