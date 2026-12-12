package predictor

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/clitest"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// spec is the spec the tests train.
var spec = model.TabularSpec{Inputs: 2, Hidden: []int{8}, Outputs: 1, Act: model.TABULAR_ACT_GELU, Task: model.TABULAR_BINARY}

// specJSON is spec as --spec takes it.
const specJSON = `{"inputs":2,"hidden":[8],"outputs":1,"act":"gelu","task":"binary"}`

// writeDataset writes a dataset of n rows and returns its path.
func writeDataset(t *testing.T, n int) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "ds.json")
	b := []byte(`{"x":[`)
	for i := 0; i < n; i++ {
		if i > 0 {
			b = append(b, ',')
		}
		b = append(b, []byte(`[1,2]`)...)
	}
	b = append(b, []byte(`],"y":[`)...)
	for i := 0; i < n; i++ {
		if i > 0 {
			b = append(b, ',')
		}
		b = append(b, '1')
	}
	b = append(b, []byte(`]}`)...)
	require.NoError(t, os.WriteFile(path, b, 0o600))
	return path
}

// trained is the predictor CreatePredictor returns for p: its features and a
// history of two epochs.
func trained(_ context.Context, p *model.Predictor) (*model.Predictor, error) {
	out := *p
	out.History = model.TabularHistory{Epochs: []model.TabularEpoch{{Epoch: 0}, {Epoch: 1}}, BestEpoch: 1, BestLoss: 0.25, Device: "cpu"}
	return &out, nil
}

func TestPredictor_Columns(t *testing.T) {
	t.Run("the spec and the run", func(t *testing.T) {
		assert.Equal(t, []string{"path", "task", "act", "layers", "features", "epochs", "best epoch", "best loss", "device"}, (&Predictor{}).Columns())
	})
}

func TestPredictor_Rows(t *testing.T) {
	t.Run("a trained model shows its best epoch", func(t *testing.T) {
		p, err := trained(context.Background(), &model.Predictor{Path: "p.st", Spec: spec, Features: []string{"a", "b"}})
		require.NoError(t, err)
		assert.Equal(t, [][]string{{"p.st", "binary", "gelu", "2-8-1", "a,b", "2", "1", "0.2500", "cpu"}}, (*Predictor)(p).Rows())
	})

	t.Run("a model read from a file has no run", func(t *testing.T) {
		assert.Equal(t, [][]string{{"p.st", "binary", "gelu", "2-8-1", "", "-", "-", "-", "-"}}, (&Predictor{Path: "p.st", Spec: spec}).Rows())
	})
}

func TestPredictor_Keys(t *testing.T) {
	t.Run("the path of the file", func(t *testing.T) {
		assert.Equal(t, []string{"p.st"}, (&Predictor{Path: "p.st"}).Keys())
	})
}

func TestEvaluation_Columns(t *testing.T) {
	t.Run("path, auc and rows", func(t *testing.T) {
		assert.Equal(t, []string{"path", "auc", "rows"}, (&Evaluation{}).Columns())
	})
}

func TestEvaluation_Rows(t *testing.T) {
	t.Run("the one row of the score", func(t *testing.T) {
		assert.Equal(t, [][]string{{"p.st", "0.9000", "40"}}, (&Evaluation{Path: "p.st", AUC: 0.9, Count: 40}).Rows())
	})
}

func TestEvaluation_Keys(t *testing.T) {
	t.Run("the path of the model", func(t *testing.T) {
		assert.Equal(t, []string{"p.st"}, (&Evaluation{Path: "p.st"}).Keys())
	})
}

func Test_readDataset(t *testing.T) {
	t.Run("reads rows and targets", func(t *testing.T) {
		ds, err := readDataset(writeDataset(t, 2))
		require.NoError(t, err)
		assert.Equal(t, model.TabularDataset{X: [][]float32{{1, 2}, {1, 2}}, Y: []float32{1, 1}}, ds)
	})

	t.Run("no path is an empty dataset", func(t *testing.T) {
		ds, err := readDataset("")
		require.NoError(t, err)
		assert.Zero(t, ds.Len())
	})

	t.Run("a missing file is an error", func(t *testing.T) {
		_, err := readDataset(filepath.Join(t.TempDir(), "nope.json"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("a file that is no JSON is invalid", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "ds.json")
		require.NoError(t, os.WriteFile(path, []byte("x"), 0o600))
		_, err := readDataset(path)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestResource(t *testing.T) {
	t.Run("create, get and evaluate", func(t *testing.T) {
		var verbs []cli.Verb
		for _, cmd := range Resource(cli.New(nil, nil, nil)) {
			assert.Equal(t, "predictor", cmd.Kind)
			verbs = append(verbs, cmd.Verb)
		}
		assert.Equal(t, []cli.Verb{cli.Create, cli.Get, cli.Evaluate}, verbs)
	})
}

func Test_create(t *testing.T) {
	t.Run("trains with the flags and prints the model", func(t *testing.T) {
		train, val := writeDataset(t, 3), writeDataset(t, 2)
		api := clitest.NewAPI(t)
		api.EXPECT().CreatePredictor(mock.Anything, mock.MatchedBy(func(p *model.Predictor) bool {
			return p.Path == "p.st" && p.Spec.Task == model.TABULAR_BINARY && len(p.Spec.Hidden) == 1 && p.Train.Len() == 3 && p.Val.Len() == 2 &&
				p.Options.Epochs == 5 && p.Options.LR == 0.01 && len(p.Features) == 2 && p.Options.Log == nil
		})).RunAndReturn(trained)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "predictor", "--spec", specJSON, "--train", train, "--val", val,
			"--out", "p.st", "--features", "a,b", "--epochs", "5", "--lr", "0.01")
		require.NoError(t, err)
		assert.Equal(t, "PATH  TASK    ACT   LAYERS  FEATURES  EPOCHS  BEST EPOCH  BEST LOSS  DEVICE\n"+
			"p.st  binary  gelu  2-8-1   a,b       2       1           0.2500     cpu\n", out)
	})

	t.Run("--verbose prints every epoch, -o json the history", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreatePredictor(mock.Anything, mock.Anything).RunAndReturn(func(ctx context.Context, p *model.Predictor) (*model.Predictor, error) {
			p.Options.Log(0, 0.5, 0.25)
			return trained(ctx, p)
		})
		out, errOut, err := clitest.Run(t, api, Resource, "", "create", "predictor", "--spec", specJSON, "--train", writeDataset(t, 1), "--out", "p.st", "-v", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, errOut, "epoch 0  train loss 0.5000  val loss 0.2500")
		assert.Contains(t, out, `"best_epoch": 1`)
		assert.Contains(t, out, `"task": "binary"`)
	})

	t.Run("-o id prints the path", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().CreatePredictor(mock.Anything, mock.Anything).RunAndReturn(trained)
		out, _, err := clitest.Run(t, api, Resource, "", "create", "predictor", "--spec", specJSON, "--train", writeDataset(t, 1), "--out", "p.st", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "p.st\n", out)
	})

	t.Run("a spec that is no JSON is invalid", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "predictor", "--spec", "{", "--train", writeDataset(t, 1), "--out", "p.st")
		assert.ErrorIs(t, err, model.ErrInvalid)
	})

	t.Run("an unknown task is invalid", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "predictor", "--spec", `{"task":"ranking"}`, "--train", writeDataset(t, 1), "--out", "p.st")
		assert.ErrorContains(t, err, "unknown task")
	})

	t.Run("a missing dataset is an error", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "predictor", "--spec", specJSON, "--train", writeDataset(t, 1),
			"--val", filepath.Join(t.TempDir(), "nope.json"), "--out", "p.st")
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("without --out the command is refused", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "create", "predictor", "--spec", specJSON, "--train", "t.json")
		assert.ErrorContains(t, err, "out")
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := clitest.NewAPI(t)
		boom := errors.New("boom")
		api.EXPECT().CreatePredictor(mock.Anything, mock.Anything).Return(nil, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "create", "predictor", "--spec", specJSON, "--train", writeDataset(t, 1), "--out", "p.st")
		assert.ErrorIs(t, err, boom)
	})
}

func Test_get(t *testing.T) {
	read := &model.Predictor{Path: "p.st", Spec: spec, Features: []string{"a", "b"}, Meta: map[string]string{"features": "a,b"}}

	t.Run("prints the spec", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetPredictor(mock.Anything, "p.st").Return(read, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "predictor", "p.st")
		require.NoError(t, err)
		assert.Contains(t, out, "p.st  binary  gelu  2-8-1   a,b")
	})

	t.Run("-o json and -o id", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetPredictor(mock.Anything, "p.st").Return(read, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "get", "predictor", "p.st", "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"act": "gelu"`)

		api = clitest.NewAPI(t)
		api.EXPECT().GetPredictor(mock.Anything, "p.st").Return(read, nil)
		out, _, err = clitest.Run(t, api, Resource, "", "get", "predictor", "p.st", "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "p.st\n", out)
	})

	t.Run("a missing file is not found", func(t *testing.T) {
		api := clitest.NewAPI(t)
		api.EXPECT().GetPredictor(mock.Anything, "nope").Return(nil, model.ErrNotFound)
		_, _, err := clitest.Run(t, api, Resource, "", "get", "predictor", "nope")
		assert.ErrorIs(t, err, model.ErrNotFound)
	})
}

func Test_evaluate(t *testing.T) {
	// withModel is a mock API on which the model file at path loads as "p".
	withModel := func(t *testing.T, path string) *mocks.MockAPI {
		api := clitest.NewAPI(t)
		api.EXPECT().CreateModel(mock.Anything, &model.Model{Kind: model.KIND_PREDICTION, Path: path}).Return(&model.Model{ID: "p"}, nil)
		return api
	}

	t.Run("prints the AUC on the dataset", func(t *testing.T) {
		api := withModel(t, "p.st")
		api.EXPECT().EvaluatePredictor(mock.Anything, "p", mock.MatchedBy(func(ds model.TabularDataset) bool { return ds.Len() == 3 })).Return(0.875, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "evaluate", "predictor", "-m", "p.st", "--data", writeDataset(t, 3))
		require.NoError(t, err)
		assert.Equal(t, "PATH  AUC     ROWS\np.st  0.8750  3\n", out)
	})

	t.Run("-o json and -o id", func(t *testing.T) {
		data := writeDataset(t, 1)
		api := withModel(t, "p.st")
		api.EXPECT().EvaluatePredictor(mock.Anything, "p", mock.Anything).Return(0.5, nil)
		out, _, err := clitest.Run(t, api, Resource, "", "evaluate", "predictor", "-m", "p.st", "--data", data, "-o", "json")
		require.NoError(t, err)
		assert.Contains(t, out, `"auc": 0.5`)

		api = withModel(t, "p.st")
		api.EXPECT().EvaluatePredictor(mock.Anything, "p", mock.Anything).Return(0.5, nil)
		out, _, err = clitest.Run(t, api, Resource, "", "evaluate", "predictor", "-m", "p.st", "--data", data, "-o", "id")
		require.NoError(t, err)
		assert.Equal(t, "p.st\n", out)
	})

	t.Run("a missing dataset is refused before loading", func(t *testing.T) {
		_, _, err := clitest.Run(t, clitest.NewAPI(t), Resource, "", "evaluate", "predictor", "-m", "p.st", "--data", filepath.Join(t.TempDir(), "nope"))
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("the error of the API is returned", func(t *testing.T) {
		api := withModel(t, "p.st")
		boom := errors.New("not binary")
		api.EXPECT().EvaluatePredictor(mock.Anything, "p", mock.Anything).Return(0, boom)
		_, _, err := clitest.Run(t, api, Resource, "", "evaluate", "predictor", "-m", "p.st", "--data", writeDataset(t, 1))
		assert.ErrorIs(t, err, boom)
	})
}
