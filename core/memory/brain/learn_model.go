package brain

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/learn/gate"
	"github.com/siherrmann/modelrunner/core/formats/gguf"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/core/modalities/llm/finetune"
	"github.com/siherrmann/modelrunner/core/templates"
	"github.com/siherrmann/modelrunner/model"
)

// learn_model.go (W6, P5b): the model-bound side of the learning cycle (worker/cycle.go). The cycle runs in its own process (ExecTrainer), and in it
// modelrunner's LoRA trainer (modalities/llm/finetune, the device training graph of modelrunner/training) trains and scores in-process:
//
//	Fitter          worker.Fitter    renders the training set with the model's chat template, trains with finetune.FineTuner (continuing from the
//	                                 previous version), commits the candidate with its provenance into the adapter registry
//	RunnerMeasurer  worker.Measurer  cloze scores with the FineTuner's per-example evaluation (device cross-entropy graph), answers with a loaded
//	                                 runner whose adapter pool holds the stack (greedy, no history: the replayer)
//	ExecTrainer     worker.Trainer   starts a whole cycle as a separate process (the idle worker; a crash or a kill never takes the chat down)

// ModelInfo is what the learning needs from the model file without loading it on a device.
type ModelInfo struct {
	Path   string
	Arch   string
	Tmpl   templates.ChatTemplate
	EndTag string // the token that ends an assistant turn
	AddBOS bool   // the tokenizer adds BOS (trainer -bos)
	Suffix string // text after the generation prompt (Flint: closed reasoning block)
	FP     string // model fingerprint (architecture + tokenizer + file name/size)
}

// OpenModelInfo reads the template, the turn end and the fingerprint of the model file.
func OpenModelInfo(path string) (*ModelInfo, error) {
	r, err := gguf.ParseFile(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	fp := llm.GGUFFingerprint(r)
	tok, err := llm.LoadTokenizer(r)
	if err != nil {
		return nil, err
	}
	arch, _ := r.GetMetadataString("general.architecture")
	tmpl := templates.DetectTemplate(arch, tok)
	probe := templates.FormatChat(tmpl, []templates.ChatMessage{{Role: "user", Content: "q"}, {Role: "assistant", Content: "§§"}})
	end := ""
	if i := strings.Index(probe, "§§"); i >= 0 {
		rest := probe[i+len("§§"):]
		if j := strings.Index(rest, "\n"); j >= 0 {
			end = rest[:j]
		} else {
			end = rest
		}
	}
	suffix := ""
	if tmpl.Name() == "flint" {
		// Flint has no end-of-turn tag (the turn ends with the EOS token) and reasons inside <think> before it answers; the Brain runs it with the
		// reasoning block closed (NoThink), so the training data does too.
		end, suffix = "", "<think>\n\n</think>\n\n"
		ids := tok.StopIDs()
		if id, ok := r.GetMetadataUint32("tokenizer.ggml.eos_token_id"); ok {
			ids = append([]int32{intconv.Wrap[int32](id)}, ids...)
		}
		if toks, ok := r.GetMetadataStringSlice("tokenizer.ggml.tokens"); ok && len(ids) > 0 && int(ids[0]) < len(toks) {
			end = toks[ids[0]] // the text of the EOS token (Decode skips special tokens)
		}
	}
	return &ModelInfo{Path: path, Arch: arch, Tmpl: tmpl, EndTag: end, Suffix: suffix, FP: fp, AddBOS: r.AddsBOS()}, nil
}

// Render is the prompt of a single user message up to where the answer starts.
func (m *ModelInfo) Render(user string) string {
	return templates.FormatChat(m.Tmpl, []templates.ChatMessage{{Role: "user", Content: user}}) + m.Suffix
}

// ModelDecoder returns the token decoder of the model's tokenizer (no GPU): the units of a principal are stored as token ids.
func ModelDecoder(path string) (func([]int32) (string, error), error) {
	r, err := gguf.ParseFile(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	tok, err := llm.LoadTokenizer(r)
	if err != nil {
		return nil, err
	}
	return tok.Decode, nil
}

// ---- the cycle process ----

// ExecTrainer implements worker.Trainer by starting a command (the cycle in its own process): "{user}" in an argument is replaced by the user.
type ExecTrainer struct {
	Name string
	Args []string
}

// Train implements worker.Trainer.
func (t ExecTrainer) Train(ctx context.Context, user string) error {
	args := make([]string, len(t.Args))
	for i, a := range t.Args {
		args[i] = strings.ReplaceAll(a, "{user}", user)
	}
	out, err := exec.CommandContext(ctx, t.Name, args...).CombinedOutput() // #nosec G204 -- the host configures the trainer command
	if err != nil {
		tail := strings.TrimSpace(string(out))
		if len(tail) > 400 {
			tail = tail[len(tail)-400:]
		}
		return fmt.Errorf("%s: %w: %s", t.Name, err, tail)
	}
	return nil
}

// ---- worker.Fitter ----

// Fitter implements worker.Fitter with modelrunner's LoRA trainer (finetune.FineTuner), in the process of the learning cycle.
type Fitter struct {
	Info     *ModelInfo
	Platform gpuer.Platform
	Reg      *worker.AdapterRegistry
	PID      string
	Work     string // work directory (candidate file, train.log)

	Rank, Epochs, Batch, MaxLen int
	LR                          float64
	Targets                     string // adapted projections of a NEW adapter
	Continue                    bool   // continue from the previous version when there is one
}

func (f *Fitter) defaults() {
	if f.Rank == 0 {
		f.Rank = 8
	}
	if f.Epochs == 0 {
		f.Epochs = 2
	}
	if f.Batch == 0 {
		f.Batch = 4
	}
	if f.MaxLen == 0 {
		f.MaxLen = 512
	}
	if f.LR == 0 {
		f.LR = 1e-4
	}
	if f.Targets == "" {
		f.Targets = "attn_q,attn_k,attn_v,attn_output"
	}
}

// TrainExamples renders the examples for the trainer: a chat example is the template-rendered prompt (not trained) followed by the answer and
// the end of the turn (trained); a plain example is its prefix (not trained) and its answer (trained).
func TrainExamples(set *worker.TrainingSet, m *ModelInfo) []model.TrainExample {
	var out []model.TrainExample
	for _, e := range set.Examples {
		var segs []model.TrainSegment
		switch {
		case e.Chat():
			segs = []model.TrainSegment{{Text: m.Render(e.Prompt)}, {Text: strings.TrimSpace(e.Answer) + m.EndTag, Train: true}}
		case e.Prefix != "":
			segs = []model.TrainSegment{{Text: e.Prefix + "\n\n"}, {Text: e.Answer, Train: true}}
		default:
			segs = []model.TrainSegment{{Text: e.Answer, Train: true}}
		}
		out = append(out, model.TrainExample{Segments: segs})
	}
	return out
}

// openFineTuner opens the model for training, its progress appended to work/train.log.
func openFineTuner(path string, platform gpuer.Platform, work string) (*finetune.FineTuner, func(), error) {
	if err := os.MkdirAll(work, 0o750); err != nil {
		return nil, nil, err
	}
	logf, err := os.OpenFile(filepath.Join(work, "train.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600) // #nosec G304 -- the cycle's own work directory
	if err != nil {
		return nil, nil, err
	}
	ft, err := finetune.New(path, finetune.Options{Platform: platform, Log: logf})
	if err != nil {
		_ = logf.Close()
		return nil, nil, err
	}
	return ft, func() { _ = ft.Close(); _ = logf.Close() }, nil
}

// Fit implements worker.Fitter.
func (f *Fitter) Fit(ctx context.Context, set *worker.TrainingSet, prev *adapter.Checkpoint, epoch uint64) (adapter.Checkpoint, error) {
	f.defaults()
	role := adapter.PrincipalRole(f.PID)
	st, err := f.Reg.Store(role)
	if err != nil {
		return adapter.Checkpoint{}, err
	}
	o := model.DefaultTrainOptions()
	o.Out = filepath.Join(f.Work, "cand.safetensors")
	o.Epochs, o.Batch, o.MaxLen, o.LR, o.SaveEvery, o.Seed, o.BOS = f.Epochs, f.Batch, f.MaxLen, f.LR, 25, 3, f.Info.AddBOS
	parent := ""
	if prev != nil && f.Continue {
		o.Resume = st.Path(*prev)
		parent = prev.ID
	} else {
		o.LoRA = model.LoRAOptions{Rank: f.Rank, Alpha: float64(2 * f.Rank), Targets: strings.Split(f.Targets, ","), Seed: o.Seed}
	}
	_ = os.Remove(o.Out)
	_ = os.Remove(o.Out + ".state.json")
	ft, done, err := openFineTuner(f.Info.Path, f.Platform, f.Work)
	if err != nil {
		return adapter.Checkpoint{}, err
	}
	t0 := time.Now()
	res, err := ft.CreateAdapter(ctx, TrainExamples(set, f.Info), nil, o)
	done()
	dur := time.Since(t0)
	if err != nil {
		return adapter.Checkpoint{}, fmt.Errorf("training failed (see %s): %w", filepath.Join(f.Work, "train.log"), err)
	}
	if res.Interrupted {
		return adapter.Checkpoint{}, ctx.Err()
	}
	if _, err := adapter.Read(o.Out); err != nil { // the trainer wrote a readable adapter
		return adapter.Checkpoint{}, err
	}
	kinds := map[string]int{}
	for k, n := range set.Counts {
		kinds[string(k)] = n
	}
	man := adapter.Manifest{ModelFingerprint: f.Info.FP, ModelName: filepath.Base(f.Info.Path), Targets: strings.Split(f.Targets, ","), TrainDataHash: set.Hash,
		Parent: parent, Principal: f.PID, Epoch: epoch, ParentVersions: map[string]string{}, Kinds: kinds,
		Train: adapter.TrainInfo{Examples: len(set.Examples), Epochs: f.Epochs, Batch: f.Batch, LR: f.LR, Seconds: dur.Seconds(), TrainerCmd: "finetune.CreateAdapter"}}
	if parent != "" {
		man.ParentVersions["principal"] = parent
	}
	for c := range set.Contributors {
		man.Contributors = append(man.Contributors, c)
	}
	return f.Reg.Commit(role, o.Out, man, filepath.Base(f.Info.Path), "principal adapter from real content and use")
}

// ---- worker.Measurer ----

// RunnerMeasurer implements worker.Measurer. Cloze scores come from the trainer's device cross-entropy graph (a FineTuner opened on the first
// cloze), answers from a loaded runner whose adapter pool holds the stack (loaded on the first answer); both are kept until Close.
type RunnerMeasurer struct {
	Info     *ModelInfo
	Platform gpuer.Platform
	Reg      *worker.AdapterRegistry
	PID      string
	Work     string
	MaxNew   int // new tokens of an answer (120)
	// Open loads a pipeline whose adapter pool has the given shape (rank 0: no pool); the cli supplies it with its model, platform and offload options.
	Open func(rank int, targets []string, minLayer int) (*llm.ModelRunner, error)

	pipe   *llm.ModelRunner
	rank   int
	ft     *finetune.FineTuner
	ftDone func()
}

// Close releases the loaded runner and the trainer.
func (m *RunnerMeasurer) Close() {
	if m.pipe != nil {
		_ = m.pipe.Close()
		m.pipe, m.rank = nil, 0
	}
	if m.ft != nil {
		m.ftDone()
		m.ft, m.ftDone = nil, nil
	}
}

// stackFile resolves a stack to the adapter file of the version (nil file: the base model).
func (m *RunnerMeasurer) stackFile(st worker.StackRef) (*adapter.File, string, error) {
	if st.Version == "" || st.Version == worker.StackBase.Version {
		return nil, "", nil
	}
	s, err := m.Reg.Store(adapter.PrincipalRole(m.PID))
	if err != nil {
		return nil, "", err
	}
	f, ck, err := s.Open(st.Version)
	if err != nil {
		return nil, "", err
	}
	return f, s.Path(ck), nil
}

func toScores(cs []model.ExampleScore) gate.ClozeScores {
	var out gate.ClozeScores
	for _, c := range cs {
		l := 0.0
		if c.Tokens > 0 {
			l = c.Loss / c.Tokens
		}
		out.Loss = append(out.Loss, l)
		out.Tokens = append(out.Tokens, c.Tokens)
		out.Exact = append(out.Exact, c.Tokens > 0 && c.Correct >= c.Tokens)
	}
	return out
}

// Cloze implements worker.Measurer: the frozen set scored with the trainer's cross-entropy graph, with the stack's adapter file or without one.
func (m *RunnerMeasurer) Cloze(ctx context.Context, f *worker.FrozenSet, st worker.StackRef) (gate.ClozeScores, error) {
	if err := ctx.Err(); err != nil {
		return gate.ClozeScores{}, err
	}
	_, path, err := m.stackFile(st)
	if err != nil {
		return gate.ClozeScores{}, err
	}
	if m.ft == nil {
		if m.ft, m.ftDone, err = openFineTuner(m.Info.Path, m.Platform, m.Work); err != nil {
			return gate.ClozeScores{}, err
		}
	}
	exs := make([]model.TrainExample, len(f.Items))
	for i, it := range f.Items {
		exs[i] = model.TrainExample{Segments: []model.TrainSegment{{Text: it.Prefix}, {Text: it.Target, Train: true}}}
	}
	each, _, err := m.ft.EvaluateAdapter(ctx, path, exs, 1024, m.Info.AddBOS)
	if err != nil {
		return gate.ClozeScores{}, err
	}
	return toScores(each), nil
}

// Answer implements worker.Measurer: greedy answers of the stack, no history (the replayer).
func (m *RunnerMeasurer) Answer(ctx context.Context, st worker.StackRef, ps []worker.Prompt) ([]string, error) {
	f, _, err := m.stackFile(st)
	if err != nil {
		return nil, err
	}
	rank, targets, minLayer := 0, []string(nil), 0
	if f != nil {
		rank = f.Rank()
		if r, e := llm.RolesOf(f); e == nil {
			targets = r
		}
		if ml, e := llm.MinLayerOf(f); e == nil {
			minLayer = ml
		}
	}
	if m.pipe == nil || rank > m.rank {
		m.Close()
		if m.Open == nil {
			return nil, errors.New("brain: RunnerMeasurer has no way to load the model")
		}
		if m.pipe, err = m.Open(rank, targets, minLayer); err != nil {
			return nil, err
		}
		m.rank = rank
	}
	mr := m.pipe
	if f == nil {
		if mr.LoRARank() > 0 {
			if err := mr.ClearAdapter(); err != nil {
				return nil, err
			}
		}
	} else {
		comp, err := adapter.Compose([]adapter.Part{{File: f, Scale: 1}}, mr.LoRARank())
		if err != nil {
			return nil, err
		}
		if err := mr.SetAdapter(comp, "measure:"+st.Version); err != nil {
			return nil, err
		}
	}
	maxNew := m.MaxNew
	if maxNew <= 0 {
		maxNew = 120
	}
	noThink := strings.Contains(strings.ToLower(mr.Extractor.GetModelConfig().Architecture), "flint")
	rp := NewReplayer(mr, maxNew, noThink)
	out := make([]string, 0, len(ps))
	for _, p := range ps {
		a, err := rp.Replay(ctx, p.Excerpts, p.Question)
		if err != nil {
			return out, err
		}
		out = append(out, a)
	}
	return out, nil
}
