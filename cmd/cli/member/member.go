// Package member is the member resource of the command line: the members of
// a group of the endless memory (--memory-dir) with their roles. create
// member adds a user, update member changes the role or whether the user's
// contributions train the group adapter, delete member removes a user (the
// contributions stay, attributed) and list member shows the members.
package member

import (
	"context"
	"strconv"
	"time"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Member is a member as the commands print it: one row.
type Member model.Member

// Columns are the columns of the table.
func (m *Member) Columns() []string { return columns }

// Rows are the one row of the member.
func (m *Member) Rows() [][]string { return [][]string{row(model.Member(*m))} }

// Keys is the user of the member.
func (m *Member) Keys() []string { return []string{m.User} }

// Members are the members list member prints, one row each.
type Members []model.Member

// Columns are the columns of the table.
func (ms Members) Columns() []string { return columns }

// Rows are the members in their order.
func (ms Members) Rows() [][]string {
	rows := make([][]string, len(ms))
	for i, m := range ms {
		rows[i] = row(m)
	}
	return rows
}

// Keys are the users of the members.
func (ms Members) Keys() []string {
	keys := make([]string, len(ms))
	for i, m := range ms {
		keys[i] = m.User
	}
	return keys
}

// columns are the columns of a member.
var columns = []string{"principal", "user", "role", "train", "added", "gone"}

// row is the row of m; a time it does not have is "-".
func row(m model.Member) []string {
	train := "-"
	if m.Train != nil {
		train = strconv.FormatBool(*m.Train)
	}
	return []string{m.Principal, m.User, m.Role, train, when(m.Added), when(m.Gone)}
}

// when is the unix ms time ms as a date and time, "-" for none.
func when(ms int64) string {
	if ms == 0 {
		return "-"
	}
	return time.UnixMilli(ms).UTC().Format("2006-01-02 15:04")
}

// Resource is the commands of the member resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{create(), update(), del(), list()}
}

// create is create member: a user added to a group.
func create() cli.Command {
	m := model.Member{Role: model.ROLE_WRITER}
	train := true
	return cli.Command{
		Verb:    cli.Create,
		Kind:    "member",
		Key:     "USER",
		Short:   "Add a user to a group of the memory",
		Long:    "Adds USER to the group --principal with --role (reader, writer or admin). The user's contributions train the group adapter unless --train=false.",
		Example: cli.Self + " create member bob --principal team --role reader --memory-dir ./mem",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&m.Principal, "principal", "", "the group")
			_ = cobra.MarkFlagRequired(f, "principal")
			f.StringVar(&m.Role, "role", m.Role, "reader, writer or admin")
			f.BoolVar(&train, "train", train, "the user's contributions may train the group adapter")
		},
		Run: func(ctx context.Context, c *cli.CLI, user string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			m.User, m.Train = user, &train
			out, err := api.CreateMember(ctx, &m)
			if err != nil {
				return nil, err
			}
			return (*Member)(out), nil
		},
	}
}

// update is update member: the role or the train flag of a member.
func update() cli.Command {
	var m model.Member
	var train bool
	var flags *pflag.FlagSet
	return cli.Command{
		Verb:    cli.Update,
		Kind:    "member",
		Key:     "USER",
		Short:   "Change the role of a member, or whether its contributions train the group adapter",
		Example: cli.Self + " update member bob --principal team --role admin\n" + cli.Self + " update member bob --principal team --train=false",
		Flags: func(f *pflag.FlagSet) {
			flags = f
			f.StringVar(&m.Principal, "principal", "", "the group")
			_ = cobra.MarkFlagRequired(f, "principal")
			f.StringVar(&m.Role, "role", "", "the new role: reader, writer or admin")
			f.BoolVar(&train, "train", false, "whether the member's contributions may train the group adapter")
		},
		Run: func(ctx context.Context, c *cli.CLI, user string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			m.User = user
			if flags.Changed("train") {
				m.Train = &train
			}
			out, err := api.UpdateMember(ctx, &m)
			if err != nil {
				return nil, err
			}
			return (*Member)(out), nil
		},
	}
}

// del is delete member: a user removed from a group.
func del() cli.Command {
	var principal string
	return cli.Command{
		Verb:    cli.Delete,
		Kind:    "member",
		Key:     "USER",
		Short:   "Remove a user from a group: read access ends, the contributions stay attributed",
		Example: cli.Self + " delete member bob --principal team",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&principal, "principal", "", "the group")
			_ = cobra.MarkFlagRequired(f, "principal")
		},
		Run: func(ctx context.Context, c *cli.CLI, user string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			return nil, api.DeleteMember(ctx, principal, user)
		},
	}
}

// list is list member: the members of a group, then the former ones.
func list() cli.Command {
	var filter model.MemberFilter
	return cli.Command{
		Verb:    cli.List,
		Kind:    "member",
		Short:   "List the members of a group, then the former ones",
		Example: cli.Self + " list member --principal team",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&filter.Principal, "principal", "", "the group")
			_ = cobra.MarkFlagRequired(f, "principal")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.ListMember(ctx, filter)
			if err != nil {
				return nil, err
			}
			return Members(out), nil
		},
	}
}
