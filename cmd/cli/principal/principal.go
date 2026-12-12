// Package principal is the principal resource of the command line: the
// groups of the endless memory (--memory-dir) and the persons that write to
// it. create principal makes a group with its first admin, delete principal
// deletes one exactly, get and list principal show the members and the size
// of the stores, export principal writes a principal's store as a tar file.
package principal

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Principal is a principal as the commands print it: one row.
type Principal model.Principal

// Columns are the columns of the table.
func (p *Principal) Columns() []string { return columns }

// Rows are the one row of the principal.
func (p *Principal) Rows() [][]string { return [][]string{row(model.Principal(*p))} }

// Keys is the id of the principal.
func (p *Principal) Keys() []string { return []string{p.ID} }

// Principals are the principals list principal prints, one row each.
type Principals []model.Principal

// Columns are the columns of the table.
func (ps Principals) Columns() []string { return columns }

// Rows are the principals in their order.
func (ps Principals) Rows() [][]string {
	rows := make([][]string, len(ps))
	for i, p := range ps {
		rows[i] = row(p)
	}
	return rows
}

// Keys are the ids of the principals.
func (ps Principals) Keys() []string {
	keys := make([]string, len(ps))
	for i, p := range ps {
		keys[i] = p.ID
	}
	return keys
}

// columns are the columns of a principal.
var columns = []string{"id", "kind", "admin", "members", "former", "blocks", "tokens"}

// row is the row of p: its members by name with their roles.
func row(p model.Principal) []string {
	members := make([]string, len(p.Members))
	for i, m := range p.Members {
		members[i] = m.User + ":" + m.Role
	}
	return []string{p.ID, p.Kind, p.Admin, strings.Join(members, ","), strconv.Itoa(len(p.Former)),
		strconv.FormatInt(p.Blocks, 10), strconv.FormatInt(p.Tokens, 10)}
}

// Resource is the commands of the principal resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{create(), del(), get(), list(), export()}
}

// create is create principal: a new group with its first admin.
func create() cli.Command {
	var p model.Principal
	return cli.Command{
		Verb:    cli.Create,
		Kind:    "principal",
		Key:     "ID",
		Short:   "Create a group of the memory with its first admin",
		Long:    "Creates the group ID (\"team\" or \"group:team\") of the memory --memory-dir with --admin as its first admin. A person's principal is there once the person writes; it is not created.",
		Example: cli.Self + " create principal team --admin alice --memory-dir ./mem",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&p.Admin, "admin", "", "the first admin of the group")
			_ = cobra.MarkFlagRequired(f, "admin")
		},
		Run: func(ctx context.Context, c *cli.CLI, id string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			p.ID = id
			out, err := api.CreatePrincipal(ctx, &p)
			if err != nil {
				return nil, err
			}
			return (*Principal)(out), nil
		},
	}
}

// del is delete principal: a group deleted exactly.
func del() cli.Command {
	return cli.Command{
		Verb:    cli.Delete,
		Kind:    "principal",
		Key:     "ID",
		Short:   "Delete a group exactly: its store, its state with the adapters and what it promoted",
		Long:    "Deletes the group ID with everything derived from it. A person's conversation is deleted with delete conversation.",
		Example: cli.Self + " delete principal team --memory-dir ./mem",
		Run: func(ctx context.Context, c *cli.CLI, id string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			return nil, api.DeletePrincipal(ctx, id)
		},
	}
}

// get is get principal: one principal with its members and its size.
func get() cli.Command {
	return cli.Command{
		Verb:    cli.Get,
		Kind:    "principal",
		Key:     "ID",
		Short:   "Show a principal: its members and the size of its store",
		Example: cli.Self + " get principal team --memory-dir ./mem\n" + cli.Self + " get principal user:alice -o json",
		Run: func(ctx context.Context, c *cli.CLI, id string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.GetPrincipal(ctx, id)
			if err != nil {
				return nil, err
			}
			return (*Principal)(out), nil
		},
	}
}

// list is list principal: all principals, or those of a user.
func list() cli.Command {
	var filter model.PrincipalFilter
	return cli.Command{
		Verb:    cli.List,
		Kind:    "principal",
		Short:   "List the principals of the memory, or those a user belongs to",
		Example: cli.Self + " list principal --memory-dir ./mem\n" + cli.Self + " list principal --user alice -o id",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&filter.User, "user", "", "only the principals this user belongs to")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			out, err := api.ListPrincipal(ctx, filter)
			if err != nil {
				return nil, err
			}
			return Principals(out), nil
		},
	}
}

// export is export principal: a principal's store as a tar file.
func export() cli.Command {
	var path string
	return cli.Command{
		Verb:    cli.Export,
		Kind:    "principal",
		Key:     "ID",
		Short:   "Write the store of a principal (a person or a group) to a tar file",
		Example: cli.Self + " export principal user:alice --out alice.tar --memory-dir ./mem",
		Flags: func(f *pflag.FlagSet) {
			f.StringVar(&path, "out", "", "the tar file to write")
			_ = cobra.MarkFlagRequired(f, "out")
		},
		Run: func(ctx context.Context, c *cli.CLI, id string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			f, err := os.Create(path) // #nosec G304 -- the user names the file to write
			if err != nil {
				return nil, err
			}
			if err := api.ExportPrincipal(ctx, id, f); err != nil {
				_ = f.Close()
				_ = os.Remove(path)
				return nil, err
			}
			if err := f.Close(); err != nil {
				return nil, fmt.Errorf("export principal %s: %w", id, err)
			}
			return nil, nil
		},
	}
}
