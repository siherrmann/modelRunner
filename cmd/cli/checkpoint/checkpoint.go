// Package checkpoint is the checkpoint resource of the command line: the
// adapter versions of a principal of the endless memory (--memory-dir).
// create checkpoint runs one learning cycle on the principal's real data and
// keeps the candidate only when the gate passes; get and list checkpoint show
// the versions, activate checkpoint makes one the active version without a
// gate and rollback checkpoint goes back to the version before.
package checkpoint

import (
	"context"
	"strconv"
	"time"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Checkpoint is an adapter version as the commands print it: one row.
type Checkpoint model.Checkpoint

// Columns are the columns of the table.
func (c *Checkpoint) Columns() []string { return columns }

// Rows are the one row of the version.
func (c *Checkpoint) Rows() [][]string { return [][]string{row(model.Checkpoint(*c))} }

// Keys is the id of the version, none when there is none (a cycle that kept
// the current version, a rollback to the base model).
func (c *Checkpoint) Keys() []string {
	if c.ID == "" {
		return nil
	}
	return []string{c.ID}
}

// Checkpoints are the versions list checkpoint prints, one row each.
type Checkpoints []model.Checkpoint

// Columns are the columns of the table.
func (cs Checkpoints) Columns() []string { return columns }

// Rows are the versions in their order.
func (cs Checkpoints) Rows() [][]string {
	rows := make([][]string, len(cs))
	for i, c := range cs {
		rows[i] = row(c)
	}
	return rows
}

// Keys are the ids of the versions.
func (cs Checkpoints) Keys() []string {
	keys := make([]string, len(cs))
	for i, c := range cs {
		keys[i] = c.ID
	}
	return keys
}

// columns are the columns of a version.
var columns = []string{"id", "principal", "status", "active", "rank", "epochs", "created", "gate"}

// row is the row of c; a version that is not there is "-".
func row(c model.Checkpoint) []string {
	id, created := c.ID, "-"
	if id == "" {
		id = "-"
	}
	if c.Created != 0 {
		created = time.UnixMilli(c.Created).UTC().Format("2006-01-02 15:04")
	}
	return []string{id, c.Principal, c.Status, strconv.FormatBool(c.Active), strconv.Itoa(c.Rank), strconv.Itoa(c.Epochs), created, c.Gate}
}

// Resource is the commands of the checkpoint resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{create(), get(), list(), activate(), rollback()}
}

// create is create checkpoint: one learning cycle of a principal.
func create() cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	var cp model.Checkpoint
	return cli.Command{
		Verb:  cli.Create,
		Kind:  "checkpoint",
		Key:   "PRINCIPAL",
		Short: "Run one learning cycle of a principal: train a candidate adapter version and gate it",
		Long: "Learns from the real data of PRINCIPAL only (verified tool traces of the outcome log, accepted exchanges, its " +
			"own units), trains a candidate adapter version of the model --model (continuing from the active one) and " +
			"measures it with the real-data monitors. The candidate becomes active only when every guard holds and a task " +
			"got significantly better; the status says what became of it: promoted, rejected or kept (too little data).",
		Example: cli.Self + " create checkpoint team --model gemma.gguf --tools coder/core/tools/file.tool --memory-dir ./mem",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			cli.CompletionFlags(f, &m)
			f.StringSliceVar(&cp.Tools, "tools", nil, "coder .tool files the tool tasks are checked against")
			f.IntVar(&cp.Rank, "rank", 0, "LoRA rank of a new adapter (0: the default)")
			f.IntVar(&cp.Epochs, "epochs", 0, "training epochs (0: the default)")
		},
		Run: func(ctx context.Context, c *cli.CLI, principal string) (any, error) {
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			cp.Principal, cp.Model = principal, id
			out, err := api.CreateCheckpoint(ctx, &cp)
			if err != nil {
				return nil, err
			}
			return (*Checkpoint)(out), nil
		},
	}
}

// get is get checkpoint: one adapter version of a principal.
func get() cli.Command {
	var principal string
	return cli.Command{
		Verb:    cli.Get,
		Kind:    "checkpoint",
		Key:     "ID",
		Short:   "Show an adapter version of a principal",
		Example: cli.Self + " get checkpoint v3 --principal team",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&principal, "principal", "", "the principal the version belongs to")
			_ = cobra.MarkFlagRequired(f, "principal")
		},
		Run: func(ctx context.Context, c *cli.CLI, id string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.GetCheckpoint(ctx, principal, id)
			if err != nil {
				return nil, err
			}
			return (*Checkpoint)(out), nil
		},
	}
}

// list is list checkpoint: the adapter versions of a principal.
func list() cli.Command {
	var filter model.CheckpointFilter
	return cli.Command{
		Verb:    cli.List,
		Kind:    "checkpoint",
		Short:   "List the adapter versions of a principal, newest first",
		Example: cli.Self + " list checkpoint --principal team",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&filter.Principal, "principal", "", "the principal")
			_ = cobra.MarkFlagRequired(f, "principal")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.ListCheckpoint(ctx, filter)
			if err != nil {
				return nil, err
			}
			return Checkpoints(out), nil
		},
	}
}

// activate is activate checkpoint: a version made active without a gate.
func activate() cli.Command {
	var principal string
	return cli.Command{
		Verb:    cli.Activate,
		Kind:    "checkpoint",
		Key:     "ID",
		Short:   "Make an adapter version the active one of a principal, without a gate",
		Example: cli.Self + " activate checkpoint v2 --principal team",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&principal, "principal", "", "the principal the version belongs to")
			_ = cobra.MarkFlagRequired(f, "principal")
		},
		Run: func(ctx context.Context, c *cli.CLI, id string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			return nil, api.ActivateCheckpoint(ctx, principal, id)
		},
	}
}

// rollback is rollback checkpoint: the version before the active one.
func rollback() cli.Command {
	return cli.Command{
		Verb:    cli.Rollback,
		Kind:    "checkpoint",
		Key:     "PRINCIPAL",
		Short:   "Re-activate the adapter version before the active one; with none left the principal runs on the base model",
		Example: cli.Self + " rollback checkpoint team",
		Run: func(ctx context.Context, c *cli.CLI, principal string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.RollbackCheckpoint(ctx, principal)
			if err != nil {
				return nil, err
			}
			return (*Checkpoint)(out), nil
		},
	}
}
