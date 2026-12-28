// Package completion is the completion resource of the command line: create
// completion runs a language model on prompts, images and audio, bench
// completion measures its prefill and decode throughput.
package completion

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Set is a completion set as the command prints it: the answer of one
// prompt, or of several each under its item number, which -o table has
// already streamed when streamed is set.
type Set struct {
	model.CompletionSet
	streamed bool
}

// String is the answer, the answers of several prompts each under its item
// number, or only the line break that ends a streamed answer.
func (s *Set) String() string {
	if s.streamed {
		return "\n"
	}
	if len(s.Items) == 1 {
		return s.Items[0].Text
	}
	var b strings.Builder
	for i, it := range s.Items {
		if i > 0 {
			b.WriteString("\n")
		}
		fmt.Fprintf(&b, "[%d] %s\n", i, it.Text)
	}
	return b.String()
}

// SamplingFlags registers on f the sampling flags into s; the values s holds
// are the defaults the help shows.
func SamplingFlags(f *pflag.FlagSet, s *model.Sampling) {
	f.Float32Var(&s.Temperature, "temperature", s.Temperature, "sampling temperature (0: greedy)")
	f.IntVar(&s.TopK, "top-k", s.TopK, "sample from the k best tokens only (0: off)")
	f.Float32Var(&s.TopP, "top-p", s.TopP, "sample from the smallest set of tokens whose probability reaches p (0: off)")
	f.Float32Var(&s.MinP, "min-p", s.MinP, "drop tokens below this fraction of the best token's probability (0: off)")
	f.Float32Var(&s.RepetitionPenalty, "repetition-penalty", s.RepetitionPenalty, "penalty of tokens already written (1: off)")
	f.Float32Var(&s.FrequencyPenalty, "frequency-penalty", s.FrequencyPenalty, "penalty growing with how often a token was written (0: off)")
	f.Float32Var(&s.PresencePenalty, "presence-penalty", s.PresencePenalty, "penalty of every token written at all (0: off)")
	f.Int64Var(&s.Seed, "seed", s.Seed, "seed of a sampled completion")
}

// SpeculativeFlags registers on f the decode strategy flags into c.
func SpeculativeFlags(f *pflag.FlagSet, c *model.CompletionSet) {
	f.StringSliceVar(&c.Speculative, "speculative", nil, "decode strategies: "+strings.Join(model.Speculatives, ", ")+" (default auto: the draft head of the model if it has one)")
	f.IntVar(&c.DraftTokens, "draft-tokens", 0, "window width of the brain draft (0: 8)")
	f.IntVar(&c.JacobiWindow, "jacobi-window", 0, "window width of jacobi decoding (0: 4)")
}

// Sampled is s when it changes anything, nil (greedy decoding) when it is
// the zero value.
func Sampled(s model.Sampling) *model.Sampling {
	if s == (model.Sampling{}) {
		return nil
	}
	return &s
}

// Resource is the commands of the completion resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{create(c), bench(c)}
}

// create is create completion.
func create(c *cli.CLI) cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	var (
		in            model.CompletionSet
		s             model.Sampling
		prompts       []string
		images        []string
		audio         string
		stdin         bool
		itemMaxTokens int
	)
	return cli.Command{
		Verb:  cli.Create,
		Kind:  "completion",
		Short: "Complete prompts, about images and audio too, with a language model",
		Long: "Loads a language model (GGUF or safetensors) and answers every " +
			"--prompt, or the prompt --stdin reads, as one batch. --image and --audio attach media to every prompt; " +
			"the model needs its vision or audio tower for them, next to the model or named by --projector. Without a prompt " +
			"they are described, read or transcribed, whatever the model is made for. With -o table a single prompt is streamed as it comes. --user reads and " +
			"extends the endless memory of that user (needs --memory-dir).",
		Example: cli.Self + " create completion --model ./gemma-4-E4B-it-Q4_K_M.gguf --prompt \"What is the capital of France?\"\n" +
			cli.Self + " create completion -m ./gemma.gguf --prompt a --prompt b --temperature 0.7 -o json\n" +
			cli.Self + " create completion -m ./gemma.gguf --image cat.png --prompt \"What is this?\"",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			cli.CompletionFlags(f, &m)
			f.StringArrayVarP(&prompts, "prompt", "t", nil, "a prompt; repeat for a batch")
			f.BoolVar(&stdin, "stdin", false, "read one prompt from standard input")
			f.StringArrayVar(&images, "image", nil, "an image every prompt is about; repeat for several")
			f.StringVar(&audio, "audio", "", "an audio clip every prompt is about (WAV or MP3)")
			f.StringVarP(&in.System, "system", "s", "", "the system prompt")
			f.IntVarP(&itemMaxTokens, "max-tokens", "n", 0, "most tokens to write per prompt (0: 128)")
			f.StringVar(&in.User, "user", "", "the user whose endless memory the completion reads and extends")
			SamplingFlags(f, &s)
			SpeculativeFlags(f, &in)
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			if stdin {
				text, err := c.Text("", true)
				if err != nil {
					return nil, err
				}
				prompts = append(prompts, text)
			}
			if len(prompts) == 0 {
				if len(images) == 0 && audio == "" {
					return nil, fmt.Errorf("%w: give a --prompt, --stdin, --image or --audio", model.ErrInvalid)
				}
				prompts = []string{""} // the model's own question about its media
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			in.Model, in.MaxTokens, in.Sampling = id, itemMaxTokens, Sampled(s)
			in.Items = make([]model.Completion, len(prompts))
			for i, p := range prompts {
				in.Items[i] = model.Completion{Prompt: p, Images: images, Audio: audio}
			}
			var emit func(model.Token)
			if c.Streaming() && len(in.Items) == 1 {
				emit = func(tok model.Token) { fmt.Fprint(c.Out, tok.Text) }
			}
			out, err := api.CreateCompletion(ctx, &in, emit)
			if err != nil {
				return nil, err
			}
			return &Set{CompletionSet: *out, streamed: emit != nil}, nil
		},
	}
}

// benchLength is a prompt length bench completion measures: its name and
// roughly how many tokens it has.
type benchLength struct {
	name   string
	tokens int
}

// benchLengths are the prompt lengths of bench completion.
var benchLengths = []benchLength{{"short", 16}, {"medium", 96}, {"long", 384}}

// benchPrompt is a prompt of roughly tokens tokens: a sentence repeated to
// about four characters a token. It opens with tag, so prompts with different
// tags share no prefix the KV cache could reuse and every run prefills all of
// its tokens.
func benchPrompt(tag string, tokens int) string {
	const base = "The quick brown fox jumps over the lazy dog near the river bank. "
	return tag + " Summarize the following text in one sentence:\n" + strings.Repeat(base, (tokens*4+len(base)-1)/len(base))
}

// BenchRow is one measurement of bench completion: a batch of Batch prompts
// of one length.
type BenchRow struct {
	Prompt       string  `json:"prompt"`
	Batch        int     `json:"batch"`
	PromptTokens int     `json:"promptTokens"`
	PrefillTokS  float64 `json:"prefillTokS"`
	DecodeTokS   float64 `json:"decodeTokS"`
	ResidentMB   float64 `json:"residentMB,omitempty"`
}

// Bench is the measurements of bench completion.
type Bench []BenchRow

// Columns are the columns of the table.
func (b Bench) Columns() []string {
	return []string{"prompt", "batch", "prompt tokens", "prefill tok/s", "decode tok/s", "decode tok/s/seq", "resident MB"}
}

// Rows are the measurements in their order; the resident memory shows only
// where the process can measure it.
func (b Bench) Rows() [][]string {
	rows := make([][]string, len(b))
	for i, r := range b {
		resident := "-"
		if r.ResidentMB > 0 {
			resident = strconv.FormatFloat(r.ResidentMB, 'f', 0, 64)
		}
		rows[i] = []string{
			r.Prompt, strconv.Itoa(r.Batch), strconv.Itoa(r.PromptTokens),
			strconv.FormatFloat(r.PrefillTokS, 'f', 1, 64), strconv.FormatFloat(r.DecodeTokS, 'f', 1, 64),
			strconv.FormatFloat(r.DecodeTokS/float64(max(r.Batch, 1)), 'f', 1, 64), resident,
		}
	}
	return rows
}

// perSecond is n tokens over d seconds, 0 for no time.
func perSecond(n int, seconds float64) float64 {
	if seconds <= 0 {
		return 0
	}
	return float64(n) / seconds
}

// bench is bench completion.
func bench(c *cli.CLI) cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	var (
		maxTokens int
		batches   []int
		warm      bool
	)
	return cli.Command{
		Verb:  cli.Bench,
		Kind:  "completion",
		Short: "Measure the prefill and decode throughput of a language model",
		Long: "Loads a language model once and runs batches of every --batches size on short, medium and long prompts " +
			"(about 16, 96 and 384 tokens), greedily for --max-tokens tokens each. Prints the prefill and decode " +
			"throughput of every batch and, where the process can measure it, its resident memory.",
		Example: cli.Self + " bench completion --model ./gemma-4-E4B-it-Q4_K_M.gguf\n" +
			cli.Self + " bench completion -m ./gemma.gguf --batches 1,8 --max-tokens 128 -o json",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			cli.CompletionFlags(f, &m)
			f.IntVarP(&maxTokens, "max-tokens", "n", 64, "tokens to decode per prompt")
			f.IntSliceVar(&batches, "batches", []int{1, 2, 4, 8}, "the batch sizes to measure")
			f.BoolVar(&warm, "warm", true, "run a small batch before measuring")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			if len(batches) == 0 || maxTokens <= 0 {
				return nil, fmt.Errorf("%w: give --batches and a positive --max-tokens", model.ErrInvalid)
			}
			for _, b := range batches {
				if b <= 0 {
					return nil, fmt.Errorf("%w: --batches %d: a batch has at least one prompt", model.ErrInvalid, b)
				}
				m.MaxBatch = max(m.MaxBatch, b)
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			runs := 0
			run := func(tokens, b, n int) (*model.CompletionSet, error) {
				runs++
				in := &model.CompletionSet{Model: id, MaxTokens: n, Speculative: []string{model.SPECULATIVE_OFF}, Items: make([]model.Completion, b)}
				for i := range in.Items {
					in.Items[i].Prompt = benchPrompt(fmt.Sprintf("[%d.%d]", runs, i), tokens)
				}
				return api.CreateCompletion(ctx, in, nil)
			}
			if warm {
				if _, err := run(16, 2, 8); err != nil {
					return nil, fmt.Errorf("warm-up: %w", err)
				}
			}
			var out Bench
			for _, l := range benchLengths {
				for _, b := range batches {
					set, err := run(l.tokens, b, maxTokens)
					if err != nil {
						return nil, fmt.Errorf("%s prompts, batch %d: %w", l.name, b, err)
					}
					st := set.Stats
					out = append(out, BenchRow{
						Prompt: l.name, Batch: b, PromptTokens: st.PromptTokens / b,
						PrefillTokS: perSecond(st.PromptTokens-st.CachedTokens, st.Prefill.Seconds()),
						DecodeTokS:  perSecond(st.OutputTokens, st.Decode.Seconds()),
						ResidentMB:  residentMB(),
					})
				}
			}
			return out, nil
		},
	}
}
