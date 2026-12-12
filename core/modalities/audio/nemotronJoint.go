package audio

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core"
)

// recJoint records the RNNT joint network for one encoder frame and one predictor state: relu(enc_proj(frame) + pred_proj(hidden))
// projected to the vocabulary. The result is a fresh [vocabSize] logits intermediate.
func recJoint(r *rec, dEncFrame, dPredHidden backend.DevicePtr, w *NemotronJointWeights, encoderDim, predHidden, jointDim, vocabSize int) (backend.DevicePtr, error) {
	dEncProj, err := r.matMul(dEncFrame, w.EncW, 1, jointDim, encoderDim, false, true)
	if err != nil {
		return nil, fmt.Errorf("joint enc projection failed: %w", err)
	}
	r.b.BiasAdd(dEncProj, w.EncB, dEncProj, 1, jointDim)

	dPredProj, err := r.matMul(dPredHidden, w.PredW, 1, jointDim, predHidden, false, true)
	if err != nil {
		return nil, fmt.Errorf("joint pred projection failed: %w", err)
	}
	r.b.BiasAdd(dPredProj, w.PredB, dPredProj, 1, jointDim)

	dSum, err := r.alloc(int64(jointDim * 4))
	if err != nil {
		return nil, fmt.Errorf("joint sum alloc failed: %w", err)
	}
	r.b.Add(dEncProj, dPredProj, dSum, jointDim)
	r.b.ReLU(dSum, dSum, jointDim)
	r.free(dEncProj)
	r.free(dPredProj)

	dLogits, err := r.matMul(dSum, w.OutW, 1, vocabSize, jointDim, false, true)
	if err != nil {
		return nil, fmt.Errorf("joint output projection failed: %w", err)
	}
	r.free(dSum)
	r.b.BiasAdd(dLogits, w.OutB, dLogits, 1, vocabSize)
	return dLogits, nil
}

// recArgMax records the top-1 reduction of a [rows, vocab] logits buffer into a fresh [rows] int32 index intermediate (the logits
// are overwritten by the reduction, like the former deviceArgMax).
func recArgMax(r *rec, dLogits backend.DevicePtr, rows, vocab int) (backend.DevicePtr, error) {
	dVals, err := r.alloc(int64(rows) * 4)
	if err != nil {
		return nil, fmt.Errorf("argmax alloc values: %w", err)
	}
	defer r.free(dVals)
	dIdx, err := r.alloc(int64(rows) * 4)
	if err != nil {
		return nil, fmt.Errorf("argmax alloc indices: %w", err)
	}
	r.b.Call("GPUTopKBatch", dLogits, dVals, dIdx, 1, vocab, rows)
	return dIdx, nil
}

// nemotronJointArgMax runs the joint network for one frame and returns the index of the largest logit. The program (joint
// network and top-1 reduction) is compiled once per weights; per call the frame and the predictor state are copied into its input
// buffers and one int32 comes back.
func nemotronJointArgMax(ctx core.GPUContext, dEncFrame, dPredHidden backend.DevicePtr, w *NemotronJointWeights, encoderDim, predHidden, jointDim, vocabSize int) (int, error) {
	c, err := compiled(ctx, w, "joint", []int{encoderDim, predHidden, jointDim, vocabSize}, func(r *rec) (*cprog, error) {
		inF, err := r.alloc(int64(encoderDim * 4))
		if err != nil {
			return nil, err
		}
		inP, err := r.alloc(int64(predHidden * 4))
		if err != nil {
			return nil, err
		}
		logits, err := recJoint(r, inF, inP, w, encoderDim, predHidden, jointDim, vocabSize)
		if err != nil {
			return nil, err
		}
		idx, err := recArgMax(r, logits, 1, vocabSize)
		if err != nil {
			return nil, err
		}
		return r.finish([]backend.DevicePtr{inF, inP}, []backend.DevicePtr{idx})
	})
	if err != nil {
		return 0, err
	}
	if err := c.launch(ctx, dEncFrame, dPredHidden); err != nil {
		return 0, err
	}
	ids, err := c.readInt32(ctx, 0, 1)
	if err != nil {
		return 0, fmt.Errorf("joint argmax: %w", err)
	}
	return int(ids[0]), nil
}
