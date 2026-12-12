// Package monitor is the monitor resource of the command line: the
// real-data monitors of a principal's adapter in the endless memory
// (--memory-dir). get monitor shows the stored view without a model, run
// monitor measures the active version now and freeze monitor takes a new
// frozen reference set.
package monitor

import (
	"context"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Monitor is the state of the monitors as the commands print it: the report.
type Monitor model.Monitor

// String is the report.
func (m *Monitor) String() string { return m.Report }

// Keys is the principal.
func (m *Monitor) Keys() []string { return []string{m.Principal} }

// Resource is the commands of the monitor resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{get(), run(), freeze()}
}

// get is get monitor: the stored view.
func get() cli.Command {
	return cli.Command{
		Verb:  cli.Get,
		Kind:  "monitor",
		Key:   "PRINCIPAL",
		Short: "Show the stored view of the monitors of a principal's adapter (no model)",
		Long: "Shows the adapter versions of PRINCIPAL, the anchor, the frozen sets, the outcome log, the trend of the metric " +
			"series and the feedback of the golden log. It loads no model.",
		Example: cli.Self + " get monitor team --memory-dir ./mem",
		Run: func(ctx context.Context, c *cli.CLI, principal string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.GetMonitor(ctx, principal)
			if err != nil {
				return nil, err
			}
			return (*Monitor)(out), nil
		},
	}
}

// run is run monitor: the active version measured now.
func run() cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	var o model.MonitorOptions
	return cli.Command{
		Verb:  cli.Run,
		Kind:  "monitor",
		Key:   "PRINCIPAL",
		Short: "Measure the active adapter version of a principal now",
		Long: "Measures the active adapter version of PRINCIPAL on the model --model: cloze on the frozen set against the " +
			"base model, the previous version and the anchor, golden replay and groundedness, and appends the result to the " +
			"metric series. With --enforce a version the gate rejects is rolled back to its previous one.",
		Example: cli.Self + " run monitor team --model gemma.gguf --enforce",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			cli.CompletionFlags(f, &m)
			f.BoolVar(&o.Enforce, "enforce", false, "roll a rejected version back")
		},
		Run: func(ctx context.Context, c *cli.CLI, principal string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			o.Model = id
			out, err := api.RunMonitor(ctx, principal, o)
			if err != nil {
				return nil, err
			}
			return (*Monitor)(out), nil
		},
	}
}

// freeze is freeze monitor: a new frozen reference set.
func freeze() cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	var o model.FreezeOptions
	return cli.Command{
		Verb:  cli.Freeze,
		Kind:  "monitor",
		Key:   "PRINCIPAL",
		Short: "Take a new frozen reference set of a principal's monitors: cloze, tools or overview",
		Long: "Takes exactly one new frozen set of PRINCIPAL: --cloze from its stored units, read with the tokenizer of " +
			"--model; --tools from the verified tool outcomes of the log; --overview from a JSONL file of questions with " +
			"their expected strings ({\"task\":...,\"accept\":[...]}). Sets are immutable: a freeze always takes a new one.",
		Example: cli.Self + " freeze monitor team --cloze --model gemma.gguf\n" + cli.Self + " freeze monitor team --tools",
		Flags: func(f *pflag.FlagSet) {
			f.StringVarP(&m.Path, "model", "m", "", "the checkpoint whose tokenizer reads the units (--cloze)")
			cli.CompletionFlags(f, &m)
			f.BoolVar(&o.Cloze, "cloze", false, "freeze a cloze set from the stored units")
			f.BoolVar(&o.Tools, "tools", false, "freeze a tool task set from the verified tool outcomes")
			f.StringVar(&o.Overview, "overview", "", "freeze an overview question set from this JSONL file")
		},
		Run: func(ctx context.Context, c *cli.CLI, principal string) (any, error) {
			api, id, err := load(ctx, c, &m)
			if err != nil {
				return nil, err
			}
			o.Model = id
			out, err := api.FreezeMonitor(ctx, principal, o)
			if err != nil {
				return nil, err
			}
			return (*Monitor)(out), nil
		},
	}
}

// load is the API with the model m loaded and its id when m has a path, the
// API alone when it has none.
func load(ctx context.Context, c *cli.CLI, m *model.Model) (modelrunner.API, string, error) {
	if m.Path == "" {
		api, err := c.API(ctx)
		return api, "", err
	}
	return c.Load(ctx, m)
}
