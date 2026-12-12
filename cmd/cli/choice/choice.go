// Package choice is the choice resource of the command line: create choice
// scores fixed options as the continuation of prompts on a language model
// opened for training, with the adapter that makes it a decision model.
package choice

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Set is a choice set as the command prints it: a row per prompt with the
// most likely option and the probability of every option.
type Set model.ChoiceSet

// Columns are the columns of the table.
func (s *Set) Columns() []string { return []string{"prompt", "choice", "p", "options"} }

// Rows are the prompts in their order.
func (s *Set) Rows() [][]string {
	rows := make([][]string, len(s.Choices))
	for i, c := range s.Choices {
		best, p := c.Best()
		choice := ""
		if best >= 0 {
			choice = c.Options[best]
		}
		rows[i] = []string{s.Prompts[i], choice, prob(p), options(c)}
	}
	return rows
}

// Keys are the chosen option of every prompt, in their order.
func (s *Set) Keys() []string {
	keys := make([]string, len(s.Choices))
	for i, c := range s.Choices {
		if best, _ := c.Best(); best >= 0 {
			keys[i] = c.Options[best]
		}
	}
	return keys
}

// prob is a probability with three decimals.
func prob(p float64) string { return strconv.FormatFloat(p, 'f', 3, 64) }

// options lists every option of c with its probability: "yes=0.900 no=0.100".
func options(c model.Choice) string {
	parts := make([]string, len(c.Options))
	for i, o := range c.Options {
		parts[i] = strings.TrimSpace(o) + "=" + prob(c.P[i])
	}
	return strings.Join(parts, " ")
}

// Resource is the commands of the choice resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_ADAPTER}
	set := model.ChoiceSet{}
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "choice",
		Short: "Score fixed options as the continuation of prompts",
		Long: "Opens the GGUF language model --model (with --adapter, a decision model trained with create adapter) and gives, " +
			"for every --prompt, the probability of every --option as its continuation: one forward pass over the prompt, " +
			"the probabilities of the options' first tokens renormalised over the options. A prompt is the exact text the " +
			"model continues (chat template applied, ending where the answer starts); every option must begin with its own token.",
		Example: cli.Self + " create choice --model m.gguf --adapter decide.safetensors --prompt \"Is the sky blue? Answer:\" --option \" yes\" --option \" no\"",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringArrayVar(&set.Prompts, "prompt", nil, "a prompt to answer (repeatable)")
			f.StringArrayVar(&set.Options, "option", nil, "an option to score (repeatable, at least two)")
			f.BoolVar(&set.BOS, "bos", false, "prepend the begin-of-sequence token")
			_ = cobra.MarkFlagRequired(f, "prompt")
			_ = cobra.MarkFlagRequired(f, "option")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			if len(set.Options) < 2 {
				return nil, fmt.Errorf("%w: give at least two --option", model.ErrInvalid)
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			set.Model = id
			out, err := api.CreateChoice(ctx, &set)
			if err != nil {
				return nil, err
			}
			return (*Set)(out), nil
		},
	}}
}
