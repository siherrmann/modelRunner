package model

import "fmt"

// TabularTask selects the output head and loss of a tabular model.
type TabularTask int

const (
	TABULAR_REGRESSION TabularTask = iota // linear outputs, mean squared error
	TABULAR_BINARY                        // one logit per output, sigmoid + binary cross-entropy
	TABULAR_MULTICLASS                    // one logit per class, softmax + cross-entropy, targets are class ids
)

// String returns the task name.
func (t TabularTask) String() string {
	switch t {
	case TABULAR_REGRESSION:
		return "regression"
	case TABULAR_BINARY:
		return "binary"
	case TABULAR_MULTICLASS:
		return "multiclass"
	}
	return fmt.Sprintf("task(%d)", int(t))
}

// MarshalText writes the task as its name, so the JSON of a spec reads "binary".
func (t TabularTask) MarshalText() ([]byte, error) { return []byte(t.String()), nil }

// UnmarshalText reads the task from its name.
func (t *TabularTask) UnmarshalText(b []byte) error {
	v, err := ParseTabularTask(string(b))
	if err != nil {
		return err
	}
	*t = v
	return nil
}

// ParseTabularTask parses the String form.
func ParseTabularTask(s string) (TabularTask, error) {
	for _, t := range []TabularTask{TABULAR_REGRESSION, TABULAR_BINARY, TABULAR_MULTICLASS} {
		if t.String() == s {
			return t, nil
		}
	}
	return 0, fmt.Errorf("unknown task %q", s)
}

// TabularActivation selects a hidden-layer activation. The values are gpuer's MGT_ACT_* kernel codes.
type TabularActivation int

const (
	TABULAR_ACT_SILU      TabularActivation = 0
	TABULAR_ACT_GELU      TabularActivation = 1
	TABULAR_ACT_GELU_TANH TabularActivation = 2
	TABULAR_ACT_RELU      TabularActivation = 3
	TABULAR_ACT_SIGMOID   TabularActivation = 4
)

// String returns the activation name.
func (a TabularActivation) String() string {
	switch a {
	case TABULAR_ACT_SILU:
		return "silu"
	case TABULAR_ACT_GELU:
		return "gelu"
	case TABULAR_ACT_GELU_TANH:
		return "gelu_tanh"
	case TABULAR_ACT_RELU:
		return "relu"
	case TABULAR_ACT_SIGMOID:
		return "sigmoid"
	}
	return fmt.Sprintf("activation(%d)", int(a))
}

// MarshalText writes the activation as its name, so the JSON of a spec reads "relu".
func (a TabularActivation) MarshalText() ([]byte, error) { return []byte(a.String()), nil }

// UnmarshalText reads the activation from its name.
func (a *TabularActivation) UnmarshalText(b []byte) error {
	v, err := ParseTabularActivation(string(b))
	if err != nil {
		return err
	}
	*a = v
	return nil
}

// ParseTabularActivation parses the String form.
func ParseTabularActivation(s string) (TabularActivation, error) {
	for _, a := range []TabularActivation{TABULAR_ACT_SILU, TABULAR_ACT_GELU, TABULAR_ACT_GELU_TANH, TABULAR_ACT_RELU, TABULAR_ACT_SIGMOID} {
		if a.String() == s {
			return a, nil
		}
	}
	return 0, fmt.Errorf("unknown activation %q", s)
}

// TabularSpec describes a multi-layer perceptron on feature vectors.
type TabularSpec struct {
	Inputs  int               `json:"inputs"`
	Hidden  []int             `json:"hidden"`
	Outputs int               `json:"outputs"`
	Act     TabularActivation `json:"act"`
	Task    TabularTask       `json:"task"`
}

// Validate checks the spec.
func (s TabularSpec) Validate() error {
	if s.Inputs < 1 || s.Outputs < 1 {
		return fmt.Errorf("inputs and outputs must be >= 1 (got %d, %d)", s.Inputs, s.Outputs)
	}
	for _, h := range s.Hidden {
		if h < 1 {
			return fmt.Errorf("hidden layer width %d", h)
		}
	}
	if s.Task == TABULAR_MULTICLASS && s.Outputs < 2 {
		return fmt.Errorf("multiclass needs >= 2 outputs")
	}
	if s.Act < TABULAR_ACT_SILU || s.Act > TABULAR_ACT_SIGMOID {
		return fmt.Errorf("invalid activation %d", s.Act)
	}
	return nil
}

// Dims returns the layer widths including input and output.
func (s TabularSpec) Dims() []int {
	d := append([]int{s.Inputs}, s.Hidden...)
	return append(d, s.Outputs)
}

// TabularDataset holds rows X (each Inputs long) and targets Y: regression and binary use Y[i*Outputs : (i+1)*Outputs]; multiclass uses one
// class id per row (len(Y) == rows). Optional per-row weights W (nil = 1).
type TabularDataset struct {
	X [][]float32 `json:"x"`
	Y []float32   `json:"y"`
	W []float32   `json:"w,omitempty"`
}

// Len returns the row count.
func (d TabularDataset) Len() int { return len(d.X) }

// Check reports whether the dataset fits the spec: rows of Inputs features, the target layout of the task, one weight per row.
func (d TabularDataset) Check(s TabularSpec) error {
	if len(d.X) == 0 {
		return fmt.Errorf("empty dataset")
	}
	want := len(d.X) * s.Outputs
	if s.Task == TABULAR_MULTICLASS {
		want = len(d.X)
	}
	if len(d.Y) != want {
		return fmt.Errorf("targets: have %d, need %d", len(d.Y), want)
	}
	if d.W != nil && len(d.W) != len(d.X) {
		return fmt.Errorf("weights: have %d, need %d", len(d.W), len(d.X))
	}
	for i, r := range d.X {
		if len(r) != s.Inputs {
			return fmt.Errorf("row %d has %d features, need %d", i, len(r), s.Inputs)
		}
	}
	if s.Task == TABULAR_MULTICLASS {
		for i, y := range d.Y {
			if y < 0 || int(y) >= s.Outputs || float32(int(y)) != y {
				return fmt.Errorf("row %d: class %v out of range", i, y)
			}
		}
	}
	return nil
}

// TabularEpoch is the history of one training epoch.
type TabularEpoch struct {
	Epoch     int     `json:"epoch"`
	TrainLoss float64 `json:"train_loss"`
	ValLoss   float64 `json:"val_loss"`
}

// TabularHistory is the result of training a tabular model.
type TabularHistory struct {
	Epochs    []TabularEpoch `json:"epochs"`
	BestEpoch int            `json:"best_epoch"`
	BestLoss  float64        `json:"best_val_loss"`
	Device    string         `json:"device"`
}

// TabularTrainOptions configures training a tabular model (AdamW, mini-batches, early stopping on the validation set). Start from
// DefaultTabularTrainOptions.
type TabularTrainOptions struct {
	Epochs      int
	BatchSize   int
	LR          float32
	WeightDecay float32
	Seed        int64
	Patience    int     // stop after this many epochs without validation improvement (0 = never)
	PosWeight   float32 // binary: weight of positive targets (0 or 1 = balanced as given)
	// Log, when set, is called after every epoch.
	Log func(epoch int, trainLoss, valLoss float64)
}

// DefaultTabularTrainOptions: 100 epochs, batch 256, learning rate 1e-3, weight decay 1e-4, patience 10.
func DefaultTabularTrainOptions() TabularTrainOptions {
	return TabularTrainOptions{Epochs: 100, BatchSize: 256, LR: 1e-3, WeightDecay: 1e-4, Seed: 1, Patience: 10}
}
