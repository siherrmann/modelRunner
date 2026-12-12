package tts

// Test-side helpers that run a recorded fragment of a component as its own one-shot program, so the unit tests of the
// individual pieces (a linear, a convolution, the flow head) exercise the SAME recorders the production programs use.

import (
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/graph/prog"
)

func linear(ctx core.GPUContext, dIn, dW, dOut backend.DevicePtr, inDim, outDim int) error {
	b := prog.New(ctx)
	recLinear(b, dIn, dW, dOut, inDim, outDim)
	return b.RunOnce()
}

func (f *flowHead) linear(_ backend.DriverContext, _ backend.MathEngine, dIn, dW, dB, dOut backend.DevicePtr, outDim, inDim int) error {
	b := prog.New(f.ctx)
	if err := f.recLinear(b, dIn, dW, dB, dOut, outDim, inDim); err != nil {
		return err
	}
	return b.RunOnce()
}

func (f *flowHead) modulate(_ backend.DriverContext, _ backend.MathEngine, dNorm, dScale, dShift, dOut backend.DevicePtr, n int) error {
	b := prog.New(f.ctx)
	f.recModulate(b, dNorm, dScale, dShift, dOut, n)
	return b.RunOnce()
}

func (f *flowHead) Decode(dCond, dNoise backend.DevicePtr) (backend.DevicePtr, error) {
	b := prog.New(f.ctx)
	dCur, err := f.recordDecode(b, dCond, dNoise)
	if err != nil {
		return nil, err
	}
	if err := b.RunOnce(); err != nil {
		return nil, err
	}
	return dCur, nil
}

func (c *streamConv) applyInto(ctx core.GPUContext, dIn, dOut backend.DevicePtr) (backend.DevicePtr, int, error) {
	b := prog.New(ctx)
	if err := b.Err(); err != nil {
		return nil, 0, err
	}
	c.record(b, dIn, dOut)
	if err := b.RunOnce(); err != nil {
		return nil, 0, err
	}
	return dOut, c.outT, nil
}

func (c *streamConvTr) applyIntoFrom(ctx core.GPUContext, dIn, dOut backend.DevicePtr) (backend.DevicePtr, int, error) {
	b := prog.New(ctx)
	if err := b.Err(); err != nil {
		return nil, 0, err
	}
	c.record(b, dIn, dOut)
	if err := b.RunOnce(); err != nil {
		return nil, 0, err
	}
	return dOut, c.outT, nil
}

func (r *seanetResBlock) apply(ctx core.GPUContext, dIn, dOut backend.DevicePtr, n int) error {
	b := prog.New(ctx)
	if err := b.Err(); err != nil {
		return err
	}
	r.record(b, dIn, dOut, n)
	return b.RunOnce()
}

func (t *streamingTransformer) project(dIn, dW, dOut backend.DevicePtr, rows, inDim, outDim int) error {
	b := prog.New(t.ctx)
	t.recProject(b, dIn, dW, dOut, rows, inDim, outDim)
	return b.RunOnce()
}
