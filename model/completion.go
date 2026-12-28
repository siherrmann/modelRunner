package model

import "time"

// The decode strategies of CompletionSet.Speculative.
const (
	// SPECULATIVE_OFF decodes plainly and wins over every other strategy.
	SPECULATIVE_OFF = "off"
	// SPECULATIVE_AUTO drafts with the model's own draft head (Model.DraftHead), a
	// model without one decodes plainly. Exact under sampling too.
	SPECULATIVE_AUTO = "auto"
	// SPECULATIVE_BRAIN drafts from the endless memory of the user (with
	// User set; plain decoding without one). Exact under sampling too.
	SPECULATIVE_BRAIN = "brain"
	// SPECULATIVE_JACOBI is lookahead self-speculation: the guesses are the
	// previous round's own choices. Greedy items only.
	SPECULATIVE_JACOBI = "jacobi"
)

// Speculatives are the decode strategies CompletionSet.Speculative accepts.
var Speculatives = []string{SPECULATIVE_OFF, SPECULATIVE_AUTO, SPECULATIVE_BRAIN, SPECULATIVE_JACOBI}

// CompletionSet is one call of CreateCompletion: the prompts run as one batch
// on the model, each item with the shared settings unless it brings its own.
// Create fills every item's Text and the set's Stats.
//
// Validation tags: cre (run the completions).
//
// Parameters:
//   - Model: the id of a loaded KIND_COMPLETION model.
//   - Items: the prompts, at least one; the results come back in their order.
//   - System: the system prompt the chat template puts in front of each one.
//   - MaxTokens: the token budget of each item that sets none (0: 128).
//   - Sampling: the sampling of each item that sets none (nil: greedy).
//   - User: the user whose endless memory the completion reads and extends
//     (needs Options.MemoryDir; "" = no memory).
//   - Speculative: the decode strategies (SPECULATIVE_OFF, ...), with
//     DraftTokens and JacobiWindow their window widths (0: defaults). Empty is
//     SPECULATIVE_AUTO.
type CompletionSet struct {
	Model        string       `json:"model" cre:"min1"`
	Items        []Completion `json:"items" cre:"min1"`
	System       string       `json:"system,omitempty"`
	User         string       `json:"user,omitempty"`
	MaxTokens    int          `json:"maxTokens,omitempty" cre:"min0"`
	Sampling     *Sampling    `json:"sampling,omitempty"`
	Speculative  []string     `json:"speculative,omitempty"`
	DraftTokens  int          `json:"draftTokens,omitempty" cre:"min0"`
	JacobiWindow int          `json:"jacobiWindow,omitempty" cre:"min0"`

	Stats CompletionStats `json:"stats"`
}

// Completion is one prompt of a CompletionSet and the text the model wrote.
//
// Parameters:
//   - Prompt: the user turn; the chat template of the model wraps it.
//   - History: the earlier turns of the conversation, oldest first; the chat
//     template puts them between System and Prompt (language models only).
//   - Images, Audio : the image files and the audio
//     clip the prompt is about, for a model with the towers to see and hear them.
//     Without a prompt the model describes, reads or transcribes them, whatever
//     its family is made for.
//   - MaxTokens, Sampling: this item's own budget and sampling.
//   - Text: the answer (filled by create).
type Completion struct {
	Prompt    string    `json:"prompt"`
	History   []Message `json:"history,omitempty"`
	Images    []string  `json:"images,omitempty"`
	Audio     string    `json:"audio,omitempty"`
	MaxTokens int       `json:"maxTokens,omitempty"`
	Sampling  *Sampling `json:"sampling,omitempty"`
	Text      string    `json:"text"`
}

// The roles of Message.Role.
const (
	// ROLE_USER is a turn of the user.
	ROLE_USER = "user"
	// ROLE_ASSISTANT is a turn the model wrote.
	ROLE_ASSISTANT = "assistant"
)

// Message is one earlier turn of a conversation: who spoke (ROLE_USER,
// ROLE_ASSISTANT) and what, with the images and
// the audio clip that came with it.
type Message struct {
	Role    string   `json:"role"`
	Content string   `json:"content"`
	Images  []string `json:"images,omitempty"`
	Audio   string   `json:"audio,omitempty"`
}

// CompletionStats is what a CompletionSet cost.
type CompletionStats struct {
	PromptTokens int           `json:"promptTokens"`
	CachedTokens int           `json:"cachedTokens"`
	OutputTokens int           `json:"outputTokens"`
	Prefill      time.Duration `json:"prefill"`
	Decode       time.Duration `json:"decode"`
}

// Token is one streamed piece of a completion or a transcription: the text
// the item Item of its set grew by.
type Token struct {
	Item int    `json:"item"`
	Text string `json:"text"`
}
