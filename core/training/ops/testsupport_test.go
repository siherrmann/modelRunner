package ops_test

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// plainWeight hides the gradient of a dense weight, like a quantized matrix that cannot be trained.
type plainWeight struct{ ops.Weight }

// plainRows is an embedding table that is no dense matrix.
type plainRows struct{ ops.RowSource }

// dense wraps values as a frozen matrix.
func dense(out, in int, v ...float32) *ops.Dense {
	return ops.NewDense(&ops.Param{Name: "w", W: tensor.FromData(v, out, in)})
}

// requirePanic asserts that f panics with a message containing want.
func requirePanic(t *testing.T, want string, f func()) {
	t.Helper()
	defer func() {
		t.Helper()
		msg, _ := recover().(string)
		require.Contains(t, msg, want)
	}()
	f()
}

// assertNoInputGrad asserts that op skips the gradient of an input nobody asked for.
func assertNoInputGrad(t *testing.T, op ops.Op, x *tensor.T) {
	t.Helper()
	y, saved := op.Forward([]*tensor.T{x})
	dx := op.Backward(&ops.BackCtx{In: []*tensor.T{x}, Out: y, Saved: saved, NeedIn: []bool{false}}, y.Clone())
	require.Len(t, dx, 1)
	assert.Nil(t, dx[0])
}
