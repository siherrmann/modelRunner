package model

// Adapter is a low-rank adapter file: CreateAdapter trains it on a model of
// KIND_ADAPTER and writes it to Path, GetAdapter reads its metadata and
// EvaluateAdapter scores it against the base model.
//
// Validation tags: cre (train the adapter, and evaluate it).
//
// Parameters:
//   - Model: the id of a loaded KIND_ADAPTER model (create, evaluate).
//   - Path: the adapter file.
//   - Data: the JSONL examples it is trained on (create) or scored on
//     (evaluate).
//   - Eval: the JSONL examples the loss is measured on before and after
//     training (create; optional).
//   - Options: the training run (create; nil: DefaultTrainOptions); evaluate
//     reads its MaxLen and BOS.
//   - Meta: the metadata stored in the file (create, get).
//   - Result: what the run did (create); evaluate fills EvalBefore with the
//     scores of the base model and EvalAfter with those of the adapter.
//   - Scores: the score of every example of Data, in order (evaluate).
type Adapter struct {
	Model   string            `json:"model" cre:"min1"`
	Path    string            `json:"path" cre:"min1"`
	Data    string            `json:"data" cre:"min1"`
	Eval    string            `json:"eval,omitempty"`
	Options *TrainOptions     `json:"-"`
	Meta    map[string]string `json:"meta,omitempty"`
	Result  TrainResult       `json:"result"`
	Scores  []AdapterScore    `json:"scores,omitempty"`
}

// AdapterScore is the score of one example with the base model and with the
// adapter.
type AdapterScore struct {
	Base    ExampleScore `json:"base"`
	Adapter ExampleScore `json:"adapter"`
}

// ChoiceSet is one call of CreateChoice: for each prompt, the probability of
// each option as its continuation. Create fills Choices in the order of
// Prompts.
//
// Validation tags: cre (score).
//
// Parameters:
//   - Model: the id of a loaded KIND_ADAPTER model.
//   - Prompts: the prompts, at least one.
//   - Options: the continuations to score, at least two.
//   - BOS: prepend the begin-of-sequence token.
type ChoiceSet struct {
	Model   string   `json:"model" cre:"min1"`
	Prompts []string `json:"prompts" cre:"min1"`
	Options []string `json:"options" cre:"min2"`
	BOS     bool     `json:"bos,omitempty"`
	Choices []Choice `json:"choices,omitempty"`
}
