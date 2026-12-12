package eval

import (
	"context"
	"os"
	"strings"
	"unicode"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// fluency.go: the fluency suite (AGENTS.md sections 5 and 6: a change to the shared path is only verified with fluent English from the Gemma-4 model AND from a
// LLaMA-family model). The main model (--model) answers "What is the capital of France?" greedily (16 tokens) and must produce a fluent English answer that
// names Paris; the LLaMA-family model (Options.Llama, default the text backbone of SmolVLM-256M) is a smoke test of the non-Gemma path: the answer must be
// non-degenerate fluent text. Not part of the memory; it guards the engine under it.

const fluencyPrompt = "What is the capital of France?"

type fluencySuite struct{}

func (fluencySuite) Name() string { return "fluency" }
func (fluencySuite) Doc() string {
	return "Gemma fluency test (\"Paris\") + LLaMA-family text smoke test (SmolVLM backbone)"
}
func (fluencySuite) NeedsModel() bool { return true }

func (fluencySuite) Thresholds() []Threshold {
	const src = "AGENTS.md section 5"
	return []Threshold{
		{Metric: "fluency.main_paris", Op: AtLeast, Bound: 1, MinN: 1, Source: src},
		{Metric: "fluency.main_fluent", Op: AtLeast, Bound: 1, MinN: 1, Source: src},
	}
}

func (fluencySuite) Setup(ctx context.Context, env *Env) (Fixture, error) {
	return Fixture{Hash: HashOf("fluency", fluencyPrompt, "16", "greedy"), Items: 1, Info: map[string]any{"prompt": fluencyPrompt, "llama": env.Opts.Llama}}, nil
}

// Fluent reports whether s reads as fluent English text: at least three words, mostly letters and ordinary punctuation, no replacement characters, no
// degenerate repetition (a word making up more than half of a longer answer, or one word repeated four times in a row), and not cut off after nothing.
func Fluent(s string) (bool, string) {
	s = strings.TrimSpace(s)
	words := strings.Fields(s)
	if len(words) < 3 {
		return false, "fewer than three words"
	}
	letters, odd := 0, 0
	for _, r := range s {
		switch {
		case r == unicode.ReplacementChar:
			return false, "replacement character"
		case unicode.IsLetter(r):
			letters++
			if r > unicode.MaxASCII && !unicode.Is(unicode.Latin, r) {
				odd++
			}
		case unicode.IsControl(r) && r != '\n' && r != '\t':
			odd++
		}
	}
	if letters*2 < len(s) {
		return false, "less than half of the characters are letters"
	}
	if odd*10 > letters {
		return false, "non-English or control characters"
	}
	count := map[string]int{}
	run := 1
	for i, w := range words {
		w = strings.ToLower(strings.Trim(w, ".,;:!?*\"'()[]"))
		count[w]++
		if i > 0 && w == strings.ToLower(strings.Trim(words[i-1], ".,;:!?*\"'()[]")) {
			if run++; run >= 4 {
				return false, "a word repeated four times in a row"
			}
		} else {
			run = 1
		}
	}
	if len(words) >= 8 {
		for w, n := range count {
			if n*2 > len(words) && len(w) > 0 {
				return false, "degenerate repetition of \"" + w + "\""
			}
		}
	}
	return true, ""
}

func fluencyAsk(ctx context.Context, pipe *llm.ModelRunner) (string, error) {
	out, _, err := pipe.CreateCompletion(ctx, []llm.Row{{Prompt: fluencyPrompt}}, llm.CompletionOptions{Config: *greedy(), MaxTokens: 16}, nil, nil)
	if err != nil {
		return "", err
	}
	return out[0], nil
}

func (fluencySuite) Run(ctx context.Context, env *Env, fx Fixture) (*Result, error) {
	pipe, err := env.Pipe()
	if err != nil {
		return nil, err
	}
	res := env.NewResult("fluency")
	res.Params = map[string]any{"prompt": fluencyPrompt, "maxTokens": 16, "main": env.Model, "llama": env.Opts.Llama}
	ans, err := fluencyAsk(ctx, pipe)
	if err != nil {
		return res, err
	}
	ok, why := Fluent(ans)
	paris := strings.Contains(strings.ToLower(ans), "paris")
	res.Print("main model: %q fluent=%v paris=%v %s\n", strings.TrimSpace(ans), ok, paris, why)
	res.AddRate("fluency.main_paris", b2i(paris), 1)
	res.AddRate("fluency.main_fluent", b2i(ok), 1)
	res.Row(map[string]any{"model": "main", "answer": strings.TrimSpace(ans), "fluent": ok, "paris": paris, "why": why})

	ll := env.Opts.Llama
	if ll != "" && !strings.HasPrefix(ll, "/") && !strings.Contains(ll, ":") {
		ll = env.path(ll)
	}
	switch {
	case ll == "":
		res.Decide("LLaMA-family text smoke test", Skipped, "skipped: no --llama model given")
	case env.Load == nil:
		res.Decide("LLaMA-family text smoke test", Skipped, "skipped: no model loader")
	default:
		if _, err := os.Stat(ll); err != nil {
			res.Decide("LLaMA-family text smoke test", Skipped, "skipped: "+ll+" not found")
			break
		}
		p2, err := env.Load(ll, 512)
		if err != nil {
			return res, err
		}
		defer p2.Close()
		ans2, err := fluencyAsk(ctx, p2)
		if err != nil {
			return res, err
		}
		ok2, why2 := Fluent(ans2)
		paris2 := strings.Contains(strings.ToLower(ans2), "paris")
		res.Print("LLaMA-family model: %q fluent=%v paris=%v %s\n", strings.TrimSpace(ans2), ok2, paris2, why2)
		res.AddRate("fluency.llama_fluent", b2i(ok2), 1)
		res.AddRate("fluency.llama_paris", b2i(paris2), 1)
		res.Row(map[string]any{"model": "llama", "path": ll, "answer": strings.TrimSpace(ans2), "fluent": ok2, "paris": paris2, "why": why2})
		v := Pass
		if !ok2 {
			v = Fail
		}
		res.Decide("LLaMA-family text smoke test: fluent English answer", v, why2)
	}
	return res, nil
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}
