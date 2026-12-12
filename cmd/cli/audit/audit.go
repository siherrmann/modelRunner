// Package audit is the audit resource of the command line: the audit log of
// the endless memory (--memory-dir), its membership changes, rollbacks and
// deletions. list audit shows it.
package audit

import (
	"context"
	"time"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Audits are the entries list audit prints, one row each, oldest first.
type Audits []model.Audit

// Columns are the columns of the table.
func (as Audits) Columns() []string {
	return []string{"time", "actor", "action", "principal", "detail"}
}

// Rows are the entries in their order.
func (as Audits) Rows() [][]string {
	rows := make([][]string, len(as))
	for i, a := range as {
		rows[i] = []string{time.UnixMilli(a.Time).UTC().Format("2006-01-02 15:04:05"), a.Actor, a.Action, a.Principal, a.Detail}
	}
	return rows
}

// Resource is the commands of the audit resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{list()}
}

// list is list audit: the whole log, or that of one principal.
func list() cli.Command {
	var filter model.AuditFilter
	return cli.Command{
		Verb:    cli.List,
		Kind:    "audit",
		Short:   "List the audit log of the memory: membership changes, rollbacks, deletions",
		Example: cli.Self + " list audit --memory-dir ./mem\n" + cli.Self + " list audit --principal team -o json",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&filter.Principal, "principal", "", "only the entries of this principal")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.ListAudit(ctx, filter)
			if err != nil {
				return nil, err
			}
			return Audits(out), nil
		},
	}
}
