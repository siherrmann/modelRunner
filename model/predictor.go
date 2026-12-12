package model

// Predictor is a tabular model file: CreatePredictor trains an MLP on Train
// (validated on Val) and saves it to Path, GetPredictor reads its spec. Load
// it with CreateModel as a KIND_PREDICTION model to run it.
//
// Validation tags: cre (train and save).
//
// Parameters:
//   - Path: the model file (safetensors).
//   - Spec: the layers, activation and task (create).
//   - Train, Val: the datasets (create; Val may be empty).
//   - Options: the training run (create; nil: DefaultTabularTrainOptions).
//   - Features, Meta: the feature names and the metadata stored with it (the
//     feature names as Meta "features", comma separated).
//   - History: the epochs of the run (filled by create).
type Predictor struct {
	Path     string               `json:"path" cre:"min1"`
	Spec     TabularSpec          `json:"spec"`
	Train    TabularDataset       `json:"-"`
	Val      TabularDataset       `json:"-"`
	Options  *TabularTrainOptions `json:"-"`
	Features []string             `json:"features,omitempty"`
	Meta     map[string]string    `json:"meta,omitempty"`
	History  TabularHistory       `json:"history"`
}

// Prediction is one call of CreatePrediction: the outputs of a tabular model
// for each input row. Create fills Outputs in the order of Inputs.
//
// Validation tags: cre (predict).
//
// Parameters:
//   - Model: the id of a loaded KIND_PREDICTION model.
//   - Inputs: the feature rows, at least one.
type Prediction struct {
	Model   string      `json:"model" cre:"min1"`
	Inputs  [][]float32 `json:"inputs" cre:"min1"`
	Outputs [][]float32 `json:"outputs,omitempty"`
}
