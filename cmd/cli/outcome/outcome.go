// Package outcome is the outcome resource of the command line: the outcome
// log of a principal of the endless memory (--memory-dir), the input of
// learning from use. create outcome records a verified tool result, list
// outcome shows the log and judge outcome records a user's verdict on a
// record.
package outcome

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Outcome is a record as the commands print it: one row.
type Outcome model.Outcome

// Columns are the columns of the table.
func (o *Outcome) Columns() []string { return columns }

// Rows are the one row of the record.
func (o *Outcome) Rows() [][]string { return [][]string{row(model.Outcome(*o))} }

// Keys is the number of the record.
func (o *Outcome) Keys() []string { return []string{strconv.FormatUint(o.Seq, 10)} }

// Outcomes are the records list outcome prints, one row each.
type Outcomes []model.Outcome

// Columns are the columns of the table.
func (l Outcomes) Columns() []string { return columns }

// Rows are the records in their order.
func (l Outcomes) Rows() [][]string {
	rows := make([][]string, len(l))
	for i, o := range l {
		rows[i] = row(o)
	}
	return rows
}

// Keys are the numbers of the records.
func (l Outcomes) Keys() []string {
	keys := make([]string, len(l))
	for i, o := range l {
		keys[i] = strconv.FormatUint(o.Seq, 10)
	}
	return keys
}

// columns are the columns of a record.
var columns = []string{"seq", "time", "kind", "task", "call", "class", "judgement"}

// row is the row of o.
func row(o model.Outcome) []string {
	at := "-"
	if o.Time != 0 {
		at = time.UnixMilli(o.Time).UTC().Format("2006-01-02 15:04:05")
	}
	return []string{strconv.FormatUint(o.Seq, 10), at, o.Kind, o.Task, o.Call, o.Class, o.Judgement}
}

// Resource is the commands of the outcome resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{create(), list(), judge()}
}

// create is create outcome: a verified tool result appended to the log.
func create() cli.Command {
	var o model.Outcome
	var exit int
	var refs []uint
	var flags *pflag.FlagSet
	return cli.Command{
		Verb:  cli.Create,
		Kind:  "outcome",
		Short: "Record a verified tool result in the outcome log of a principal",
		Long: "Appends the tool call --call made for --task to the outcome log of --principal. Without --class the class " +
			"is derived from --exit and --result: ok, empty, error, missing-path or test-red.",
		Example: cli.Self + " create outcome --principal team --task \"list the handlers\" --call \"go tool miner query file handler\" --exit 0 --result \"...\"",
		Flags: func(f *pflag.FlagSet) {
			flags = f
			f.StringVar(&o.Principal, "principal", "", "the principal whose log it is")
			_ = cobra.MarkFlagRequired(f, "principal")
			f.StringVar(&o.Task, "task", "", "the task as the user worded it")
			_ = cobra.MarkFlagRequired(f, "task")
			f.StringVar(&o.Call, "call", "", "the tool call that was made")
			_ = cobra.MarkFlagRequired(f, "call")
			f.StringVar(&o.Class, "class", "", "ok, empty, error, missing-path or test-red (default: from --exit and --result)")
			f.IntVar(&exit, "exit", 0, "the exit code of the call")
			f.StringVar(&o.Output, "result", "", "what the call printed")
			f.UintSliceVar(&refs, "refs", nil, "the memory blocks the call was based on")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			if flags.Changed("exit") {
				o.Exit = &exit
			}
			for _, r := range refs {
				o.Refs = append(o.Refs, uint64(r))
			}
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.CreateOutcome(ctx, &o)
			if err != nil {
				return nil, err
			}
			return (*Outcome)(out), nil
		},
	}
}

// list is list outcome: the records of a principal's log.
func list() cli.Command {
	var filter model.OutcomeFilter
	return cli.Command{
		Verb:    cli.List,
		Kind:    "outcome",
		Short:   "List the outcome log of a principal, oldest first, each record with its judgement",
		Example: cli.Self + " list outcome --principal team --limit 20",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&filter.Principal, "principal", "", "the principal whose log it is")
			_ = cobra.MarkFlagRequired(f, "principal")
			f.IntVar(&filter.Limit, "limit", 0, "only the newest records (0: all)")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.ListOutcome(ctx, filter)
			if err != nil {
				return nil, err
			}
			return Outcomes(out), nil
		},
	}
}

// judge is judge outcome: a user's verdict on a record.
func judge() cli.Command {
	var seq uint64
	var verdict string
	return cli.Command{
		Verb:    cli.Judge,
		Kind:    "outcome",
		Key:     "PRINCIPAL",
		Short:   "Record a user's verdict on a record of the outcome log",
		Long:    "Judges the record --seq of the outcome log of PRINCIPAL (0: the newest) as --verdict good or bad.",
		Example: cli.Self + " judge outcome team --verdict good\n" + cli.Self + " judge outcome team --seq 12 --verdict bad",
		Flags: func(f *pflag.FlagSet) {
			f.Uint64Var(&seq, "seq", 0, "the number of the record (0: the newest)")
			f.StringVar(&verdict, "verdict", "", "good or bad")
			_ = cobra.MarkFlagRequired(f, "verdict")
		},
		Run: func(ctx context.Context, c *cli.CLI, principal string) (any, error) {
			good, err := parseVerdict(verdict)
			if err != nil {
				return nil, err
			}
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			return nil, api.JudgeOutcome(ctx, principal, seq, good)
		},
	}
}

// parseVerdict reports whether v is the verdict good; bad is false, anything
// else is invalid.
func parseVerdict(v string) (bool, error) {
	switch strings.ToLower(v) {
	case "good":
		return true, nil
	case "bad":
		return false, nil
	}
	return false, fmt.Errorf("%w: verdict %q: good or bad", model.ErrInvalid, v)
}
