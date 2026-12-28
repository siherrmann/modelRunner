package arch_test

import (
	"fmt"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/arch"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// brokenWeights serves random tensors, records every name it is asked for and fails for the tensor named missing.
type brokenWeights struct {
	arch.Random
	missing string
	asked   []string
}

func (b *brokenWeights) ask(name string) error {
	b.asked = append(b.asked, name)
	if name == b.missing {
		return fmt.Errorf("tensor %q is damaged", name)
	}
	return nil
}

func (b *brokenWeights) Matrix(name string, out, in int) (ops.Weight, error) {
	if err := b.ask(name); err != nil {
		return nil, err
	}
	return b.Random.Matrix(name, out, in)
}

func (b *brokenWeights) Rows(name string, rows, dim int) (ops.RowSource, error) {
	if err := b.ask(name); err != nil {
		return nil, err
	}
	return b.Random.Rows(name, rows, dim)
}

func (b *brokenWeights) Vector(name string, n int, def float32) (*ops.Param, error) {
	if err := b.ask(name); err != nil {
		return nil, err
	}
	return b.Random.Vector(name, n, def)
}

func (b *brokenWeights) Experts(name string, n, out, in int) ([]ops.Weight, error) {
	if err := b.ask(name); err != nil {
		return nil, err
	}
	return b.Random.Experts(name, n, out, in)
}

// requireEveryTensor builds spec once per tensor it reads with that tensor damaged: every build must fail with the error of this tensor.
func requireEveryTensor(t *testing.T, spec arch.Spec) {
	t.Helper()
	all := &brokenWeights{}
	_, err := arch.Build(spec, all)
	require.NoError(t, err)
	require.NotEmpty(t, all.asked)
	for _, name := range all.asked {
		m, err := arch.Build(spec, &brokenWeights{missing: name})
		assert.ErrorContains(t, err, fmt.Sprintf("tensor %q is damaged", name))
		assert.Nil(t, m)
	}
}
