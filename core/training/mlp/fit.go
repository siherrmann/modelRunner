package mlp

import (
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/siherrmann/modelrunner/model"
)

// Config controls Fit.
type Config struct {
	Epochs    int
	BatchSize int
	Optimizer AdamW
	Seed      int64
	Patience  int     // stop after this many epochs without validation improvement (0 = never)
	PosWeight float32 // binary: weight of positive targets (0 or 1 = balanced as given)
	Log       func(epoch int, trainLoss, valLoss float64)
}

// DefaultConfig: 100 epochs, batch 256, AdamW defaults, patience 10.
func DefaultConfig() Config {
	return Config{Epochs: 100, BatchSize: 256, Optimizer: DefaultAdamW(), Seed: 1, Patience: 10}
}

// LossGrad computes the mean loss of a batch and writes dLoss/dOutput into grad (same layout as out).
// out holds raw outputs (logits for classification). Row weights w may be nil.
func LossGrad(task model.TabularTask, out, y, w []float32, rows, outputs int, posWeight float32, grad []float32) float64 {
	var total, wsum float64
	rowW := func(i int) float64 {
		if w == nil {
			return 1
		}
		return float64(w[i])
	}
	for i := 0; i < rows; i++ {
		wsum += rowW(i)
	}
	if wsum <= 0 {
		wsum = 1
	}
	switch task {
	case model.TABULAR_REGRESSION:
		for i := 0; i < rows; i++ {
			for j := 0; j < outputs; j++ {
				k := i*outputs + j
				d := float64(out[k] - y[k])
				total += rowW(i) * d * d
				grad[k] = float32(2 * rowW(i) * d / (wsum * float64(outputs)))
			}
		}
		return total / (wsum * float64(outputs))
	case model.TABULAR_BINARY:
		pw := float64(posWeight)
		if pw <= 0 {
			pw = 1
		}
		for i := 0; i < rows; i++ {
			for j := 0; j < outputs; j++ {
				k := i*outputs + j
				z, t := float64(out[k]), float64(y[k])
				p := 1 / (1 + math.Exp(-z))
				cw := rowW(i) * (1 + (pw-1)*t)
				// numerically stable BCE with logits: max(z,0) - z*t + log(1+exp(-|z|))
				total += cw * (math.Max(z, 0) - z*t + math.Log1p(math.Exp(-math.Abs(z))))
				grad[k] = float32(cw * (p - t) / (wsum * float64(outputs)))
			}
		}
		return total / (wsum * float64(outputs))
	default: // multiclass
		for i := 0; i < rows; i++ {
			row := out[i*outputs : (i+1)*outputs]
			mx := float64(row[0])
			for _, z := range row {
				mx = math.Max(mx, float64(z))
			}
			var s float64
			for _, z := range row {
				s += math.Exp(float64(z) - mx)
			}
			t := int(y[i])
			total += rowW(i) * (math.Log(s) + mx - float64(row[t]))
			for j, z := range row {
				p := math.Exp(float64(z)-mx) / s
				if j == t {
					p--
				}
				grad[i*outputs+j] = float32(rowW(i) * p / wsum)
			}
		}
		return total / wsum
	}
}

// targetsOf gathers the targets and row weights of the rows idx.
func targetsOf(d model.TabularDataset, idx []int, s model.TabularSpec) ([]float32, []float32) {
	per := s.Outputs
	if s.Task == model.TABULAR_MULTICLASS {
		per = 1
	}
	y := make([]float32, 0, len(idx)*per)
	var w []float32
	if d.W != nil {
		w = make([]float32, 0, len(idx))
	}
	for _, i := range idx {
		y = append(y, d.Y[i*per:(i+1)*per]...)
		if w != nil {
			w = append(w, d.W[i])
		}
	}
	return y, w
}

// evalLoss computes the mean loss of a dataset with the network's current weights.
func evalLoss(n *Network, m *MLP, d model.TabularDataset, posWeight float32) (float64, error) {
	idx := make([]int, d.Len())
	for i := range idx {
		idx[i] = i
	}
	return runEpoch(n, m, d, idx, Config{BatchSize: n.MaxBatch, PosWeight: posWeight}, false)
}

func runEpoch(n *Network, m *MLP, d model.TabularDataset, idx []int, cfg Config, learn bool) (float64, error) {
	s := m.Spec
	xbuf := make([]float32, n.MaxBatch*s.Inputs)
	var total, weight float64
	for start := 0; start < len(idx); start += n.MaxBatch {
		bi := idx[start:min(start+n.MaxBatch, len(idx))]
		rows := len(bi)
		batch := make([][]float32, rows)
		for k, i := range bi {
			batch[k] = d.X[i]
		}
		m.Standardize(batch, xbuf)
		if err := n.SetInput(xbuf[:rows*s.Inputs]); err != nil {
			return 0, err
		}
		o, err := n.Forward(rows)
		if err != nil {
			return 0, err
		}
		if err := n.Dev.Sync(); err != nil {
			return 0, err
		}
		out := make([]float32, rows*s.Outputs)
		if err := n.Dev.Download(o, out); err != nil {
			return 0, err
		}
		y, w := targetsOf(d, bi, s)
		grad := make([]float32, len(out))
		loss := LossGrad(s.Task, out, y, w, rows, s.Outputs, cfg.PosWeight, grad)
		if math.IsNaN(loss) || math.IsInf(loss, 0) {
			return 0, fmt.Errorf("loss became %v (learning rate too high?)", loss)
		}
		total += loss * float64(rows)
		weight += float64(rows)
		if learn {
			if err := n.Backward(grad, rows); err != nil {
				return 0, err
			}
			if err := n.Step(cfg.Optimizer); err != nil {
				return 0, err
			}
		}
	}
	return total / weight, nil
}

// Fit trains m on dev. Standardization is fitted on train. With a non-empty val set the best
// epoch (lowest validation loss) is kept and training stops after cfg.Patience epochs without
// improvement; otherwise the last epoch is kept. m is updated in place.
func Fit(dev Device, m *MLP, train, val model.TabularDataset, cfg Config) (*model.TabularHistory, error) {
	if err := train.Check(m.Spec); err != nil {
		return nil, fmt.Errorf("train set: %w", err)
	}
	if val.Len() > 0 {
		if err := val.Check(m.Spec); err != nil {
			return nil, fmt.Errorf("validation set: %w", err)
		}
	}
	if cfg.Epochs < 1 || cfg.BatchSize < 1 {
		return nil, fmt.Errorf("epochs and batch size must be >= 1")
	}
	m.FitStandardization(train.X)
	n, err := NewNetwork(dev, m, cfg.BatchSize, true)
	if err != nil {
		return nil, err
	}
	defer n.Close()
	rng := rand.New(rand.NewSource(cfg.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	idx := make([]int, train.Len())
	for i := range idx {
		idx[i] = i
	}
	h := &model.TabularHistory{BestLoss: math.Inf(1), BestEpoch: -1, Device: dev.Name()}
	best := m.Clone()
	since := 0
	for e := 1; e <= cfg.Epochs; e++ {
		rng.Shuffle(len(idx), func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
		tl, err := runEpoch(n, m, train, idx, cfg, true)
		if err != nil {
			return h, fmt.Errorf("epoch %d: %w", e, err)
		}
		vl := tl
		if val.Len() > 0 {
			if vl, err = evalLoss(n, m, val, cfg.PosWeight); err != nil {
				return h, err
			}
		}
		h.Epochs = append(h.Epochs, model.TabularEpoch{Epoch: e, TrainLoss: tl, ValLoss: vl})
		if cfg.Log != nil {
			cfg.Log(e, tl, vl)
		}
		if vl < h.BestLoss-1e-9 {
			h.BestLoss, h.BestEpoch, since = vl, e, 0
			if err := n.CopyTo(best); err != nil {
				return h, err
			}
		} else {
			since++
			if cfg.Patience > 0 && val.Len() > 0 && since >= cfg.Patience {
				break
			}
		}
	}
	if val.Len() == 0 {
		if err := n.CopyTo(best); err != nil {
			return h, err
		}
	}
	m.W, m.B = best.W, best.B
	return h, nil
}

// AUC is the area under the ROC curve of scores against binary labels (ties averaged).
func AUC(scores, labels []float32) float64 {
	type p struct{ s, y float32 }
	ps := make([]p, len(scores))
	for i := range scores {
		ps[i] = p{scores[i], labels[i]}
	}
	sort.Slice(ps, func(i, j int) bool { return ps[i].s < ps[j].s })
	var pos, neg, rankSum float64
	for i := 0; i < len(ps); {
		j := i
		for j < len(ps) && ps[j].s == ps[i].s {
			j++
		}
		avg := float64(i+j+1) / 2 // 1-based average rank of the tie group
		for k := i; k < j; k++ {
			if ps[k].y > 0.5 {
				rankSum += avg
				pos++
			} else {
				neg++
			}
		}
		i = j
	}
	if pos == 0 || neg == 0 {
		return math.NaN()
	}
	return (rankSum - pos*(pos+1)/2) / (pos * neg)
}
