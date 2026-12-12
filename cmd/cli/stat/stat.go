// Package stat is the stat resource of the command line: the state of the
// endless memory (--memory-dir). get stat shows its format, the size of the
// global scope, of a user's stream and of the principals and, with --map, the
// orientation map a turn puts in front of a question.
package stat

import (
	"context"
	"fmt"
	"strings"
	"text/tabwriter"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// Stat is the state of the memory as get stat prints it: the format, a row
// per store and the map.
type Stat model.Stat

// String is the format line, the stores in aligned columns and the map.
func (s *Stat) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "format %s\n", s.Format)
	tw := tabwriter.NewWriter(&b, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "STORE\tBLOCKS\tTOKENS\tRUNS\tDISK BYTES\tEPOCH")
	line := func(name string, st model.StoreStat) {
		fmt.Fprintf(tw, "%s\t%d\t%d\t%d\t%d\t%d\n", name, st.Blocks, st.Tokens, st.Runs, st.DiskBytes, st.Epoch)
	}
	line("global", s.Global)
	if s.User != nil {
		line("user", *s.User)
	}
	for _, p := range s.Principals {
		line(p.Principal, p.Store)
	}
	_ = tw.Flush()
	if s.Map != "" {
		b.WriteString("map:\n" + s.Map)
	}
	return b.String()
}

// Resource is the commands of the stat resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{get()}
}

// get is get stat: the state of the memory.
func get() cli.Command {
	m := model.Model{Kind: model.KIND_COMPLETION}
	var o model.StatOptions
	return cli.Command{
		Verb:        cli.Get,
		Kind:        "stat",
		Key:         "USER",
		KeyOptional: true,
		Short:       "Show the state of the memory: its format and the size of its stores",
		Long: "Shows the format of the memory, the size of the global scope and of the principals and, with USER, the size " +
			"of the user's stream (the principals are then those the user belongs to). --map N adds the orientation map a " +
			"turn puts in front of a question, in about N words: of the user's stream, or of the global scope; --model " +
			"writes it with that model's tokenizer (without one: the topics as token ids).",
		Example: cli.Self + " get stat --memory-dir ./mem\n" + cli.Self + " get stat alice --map 80 --model gemma.gguf",
		Flags: func(f *pflag.FlagSet) {
			f.IntVar(&o.MapWords, "map", 0, "the orientation map in about this many words (0: none)")
			f.StringVarP(&m.Path, "model", "m", "", "the checkpoint whose tokenizer writes the map")
			cli.CompletionFlags(f, &m)
		},
		Run: func(ctx context.Context, c *cli.CLI, user string) (any, error) {
			api, id, err := load(ctx, c, &m)
			if err != nil {
				return nil, err
			}
			o.Model = id
			out, err := api.GetStat(ctx, user, o)
			if err != nil {
				return nil, err
			}
			return (*Stat)(out), nil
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
