// Package rollback is the rollback resource of the command line: exact,
// crash-safe rollbacks of a principal of the endless memory (--memory-dir).
// create rollback rolls a principal back to an epoch or a time, or removes
// what one member wrote; list rollback shows the finished ones and resume
// rollback finishes those a crash interrupted.
package rollback

import (
	"context"
	"fmt"
	"strconv"
	"time"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Rollback is a rollback as the commands print it: one row.
type Rollback model.Rollback

// Columns are the columns of the table.
func (r *Rollback) Columns() []string { return columns }

// Rows are the one row of the rollback.
func (r *Rollback) Rows() [][]string { return [][]string{row(model.Rollback(*r))} }

// Keys is the id of the rollback, none for a dry run.
func (r *Rollback) Keys() []string {
	if r.ID == "" {
		return nil
	}
	return []string{r.ID}
}

// Rollbacks are the rollbacks list rollback prints, one row each.
type Rollbacks []model.Rollback

// Columns are the columns of the table.
func (rs Rollbacks) Columns() []string { return columns }

// Rows are the rollbacks in their order.
func (rs Rollbacks) Rows() [][]string {
	rows := make([][]string, len(rs))
	for i, r := range rs {
		rows[i] = row(r)
	}
	return rows
}

// Keys are the ids of the rollbacks.
func (rs Rollbacks) Keys() []string {
	keys := make([]string, len(rs))
	for i, r := range rs {
		keys[i] = r.ID
	}
	return keys
}

// columns are the columns of a rollback.
var columns = []string{"id", "principal", "to", "removed", "tokens", "user", "reason"}

// row is the row of r: where it rolled back to in one cell.
func row(r model.Rollback) []string {
	id := r.ID
	if r.DryRun {
		id = "(dry run)"
	}
	return []string{id, r.Principal, target(r), strconv.Itoa(r.Removed), strconv.FormatInt(r.Tokens, 10), r.User, r.Reason}
}

// target is what r rolls back to: an epoch, a time or a contributor's writes.
func target(r model.Rollback) string {
	switch {
	case r.ToEpoch != nil:
		return "epoch " + strconv.FormatUint(*r.ToEpoch, 10)
	case !r.ToTime.IsZero():
		return r.ToTime.UTC().Format(time.RFC3339)
	case r.Contributor != "" && !r.Since.IsZero():
		return r.Contributor + " since " + r.Since.UTC().Format(time.RFC3339)
	case r.Contributor != "":
		return r.Contributor
	}
	return "-"
}

// parseWhen is the time s names: relative to now ("-2h", "-30m"), RFC 3339,
// or a local date with or without a time ("2006-01-02 15:04:05",
// "2006-01-02 15:04", "2006-01-02").
func parseWhen(s string, now time.Time) (time.Time, error) {
	if d, err := time.ParseDuration(s); err == nil {
		return now.Add(d), nil
	}
	if t, err := time.Parse(time.RFC3339, s); err == nil {
		return t, nil
	}
	for _, layout := range []string{"2006-01-02 15:04:05", "2006-01-02 15:04", "2006-01-02"} {
		if t, err := time.ParseInLocation(layout, s, time.Local); err == nil {
			return t, nil
		}
	}
	return time.Time{}, fmt.Errorf("%w: time %q: give a duration (-2h), RFC 3339 or 2006-01-02 [15:04[:05]]", model.ErrInvalid, s)
}

// Resource is the commands of the rollback resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{create(), list(), resume()}
}

// create is create rollback: a principal rolled back exactly.
func create() cli.Command {
	var r model.Rollback
	var epoch uint64
	var toTime, since string
	var flags *pflag.FlagSet
	return cli.Command{
		Verb:  cli.Create,
		Kind:  "rollback",
		Key:   "PRINCIPAL",
		Short: "Roll a principal back exactly: to an epoch or a time, or remove what a member wrote",
		Long: "Rolls PRINCIPAL back, exactly and crash-safe, with everything derived from what is removed and the adapter " +
			"versions trained on it: to --to-epoch or --to-time, or by removing what --contributor wrote (since --since). " +
			"--dry-run only reports what would be removed. A time is relative (-2h), RFC 3339 or 2006-01-02 [15:04[:05]].",
		Example: cli.Self + " create rollback team --contributor bob --since -2h --reason spam\n" +
			cli.Self + " create rollback user:alice --to-time \"2026-12-01 09:00\" --dry-run",
		Flags: func(f *pflag.FlagSet) {
			flags = f
			f.Uint64Var(&epoch, "to-epoch", 0, "roll back to this write epoch")
			f.StringVar(&toTime, "to-time", "", "roll back to this time")
			f.StringVar(&r.Contributor, "contributor", "", "remove what this member wrote")
			f.StringVar(&since, "since", "", "with --contributor: only what was written since this time")
			f.StringVar(&r.User, "user", "", "act as this user (default: the system administrator)")
			f.StringVar(&r.Reason, "reason", "", "why, kept in the audit log")
			f.BoolVar(&r.DryRun, "dry-run", false, "only report what would be removed")
		},
		Run: func(ctx context.Context, c *cli.CLI, principal string) (any, error) {
			r.Principal = principal
			if flags.Changed("to-epoch") {
				r.ToEpoch = &epoch
			}
			now := time.Now()
			for _, w := range []struct {
				s  string
				to *time.Time
			}{{toTime, &r.ToTime}, {since, &r.Since}} {
				if w.s == "" {
					continue
				}
				t, err := parseWhen(w.s, now)
				if err != nil {
					return nil, err
				}
				*w.to = t
			}
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.CreateRollback(ctx, &r)
			if err != nil {
				return nil, err
			}
			return (*Rollback)(out), nil
		},
	}
}

// list is list rollback: the finished rollbacks of a principal.
func list() cli.Command {
	var filter model.RollbackFilter
	return cli.Command{
		Verb:    cli.List,
		Kind:    "rollback",
		Short:   "List the finished rollbacks of a principal, oldest first",
		Example: cli.Self + " list rollback --principal team",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&filter.Principal, "principal", "", "the principal")
			_ = cobra.MarkFlagRequired(f, "principal")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.ListRollback(ctx, filter)
			if err != nil {
				return nil, err
			}
			return Rollbacks(out), nil
		},
	}
}

// resume is resume rollback: the rollbacks a crash interrupted, finished.
func resume() cli.Command {
	return cli.Command{
		Verb:    cli.Resume,
		Kind:    "rollback",
		Short:   "Finish the rollbacks a crash interrupted",
		Long:    "Finishes the rollbacks a crash interrupted. The memory also does so whenever a completion with a user opens it.",
		Example: cli.Self + " resume rollback --memory-dir ./mem",
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			return nil, api.ResumeRollback(ctx)
		},
	}
}
