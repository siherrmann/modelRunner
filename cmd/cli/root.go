package cli

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/spf13/cobra"
)

// NewRoot builds the command tree of one run from cmds: one cobra command per
// verb that has commands, in the order of Verbs and grouped by Groups, under
// it one per kind in the order of cmds; a direct verb is its command itself.
// Two commands for the same verb and kind, a direct verb with a kind or a
// resource verb without one are refused.
func NewRoot(c *CLI, cmds []Command) (*cobra.Command, error) {
	cobra.EnableCommandSorting = false
	root := &cobra.Command{
		Use:   Self,
		Short: "Run AI models locally on the GPU: language, vision, image, speech, embedding and tabular models",
		Long: "modelrunner loads models and runs them on the device of this machine (Metal, CUDA, ROCm or the CPU), " +
			"trains low-rank adapters and tabular models and administers the endless memory. " +
			"Every command is VERB KIND [KEY] (create completion --model m.gguf --prompt hi, list principal); " +
			"only the workflow chat takes no kind. A command that runs a model loads it from --model for the run.",
		PersistentPreRunE: func(*cobra.Command, []string) error { return c.check() },
		SilenceErrors:     true,
		SilenceUsage:      true,
	}
	root.CompletionOptions.DisableDefaultCmd = true
	root.SetIn(c.In)
	root.SetOut(c.Out)
	root.SetErr(c.Err)
	c.addFlags(root.PersistentFlags())
	// A group shows only with a verb in it: the help lists no empty heading.
	for _, g := range Groups {
		if slices.ContainsFunc(cmds, func(cmd Command) bool { return slices.Contains(g.Verbs, cmd.Verb) }) {
			root.AddGroup(&cobra.Group{ID: g.ID, Title: g.Title})
		}
	}

	seen := map[string]bool{}
	for _, cmd := range cmds {
		id := string(cmd.Verb) + " " + cmd.Kind
		switch {
		case cmd.Verb.Group() == "":
			return nil, fmt.Errorf("command %q: %q is no verb", id, cmd.Verb)
		case cmd.Verb.Direct() != (cmd.Kind == ""):
			return nil, fmt.Errorf("command %q: a workflow has no kind, a resource verb has one", id)
		case seen[id]:
			return nil, fmt.Errorf("command %q is defined twice", id)
		}
		seen[id] = true
	}
	for _, v := range Verbs {
		var parent *cobra.Command
		for _, cmd := range cmds {
			if cmd.Verb != v {
				continue
			}
			if v.Direct() {
				cc := cobraCommand(c, cmd, string(v))
				cc.GroupID = v.Group()
				root.AddCommand(cc)
				continue
			}
			if parent == nil {
				parent = &cobra.Command{Use: string(v), Short: v.Short(), GroupID: v.Group()}
				root.AddCommand(parent)
			}
			parent.AddCommand(cobraCommand(c, cmd, cmd.Kind))
		}
	}
	return root, nil
}

// cobraCommand is the cobra command of cmd, named name: the key is its one
// positional argument, the result is printed with Print.
func cobraCommand(c *CLI, cmd Command, name string) *cobra.Command {
	use, args := name, cobra.NoArgs
	switch key := strings.ToUpper(cmd.Key); {
	case key != "" && cmd.KeyOptional:
		use, args = name+" ["+key+"]", cobra.MaximumNArgs(1)
	case key != "":
		use, args = name+" "+key, cobra.ExactArgs(1)
	}
	cc := &cobra.Command{
		Use:     use,
		Short:   cmd.Short,
		Long:    cmd.Long,
		Example: cmd.Example,
		Args:    args,
		RunE: func(cc *cobra.Command, args []string) error {
			ctx := cc.Context()
			key := ""
			if len(args) == 1 {
				key = args[0]
			}
			v, err := cmd.Run(ctx, c, key)
			if err != nil {
				return err
			}
			if v == nil {
				v = Done{Verb: cmd.Verb, Kind: cmd.Kind, Key: key}
			}
			return Print(c, v)
		},
	}
	if cmd.Flags != nil {
		cmd.Flags(cc.Flags())
	}
	return cc
}

// Execute runs the command line args with the commands cmds and closes what
// the run opened. A failing run's error is printed once, to c.Err, and
// returned: the caller exits with 1.
func Execute(ctx context.Context, c *CLI, cmds []Command, args []string) error {
	root, err := NewRoot(c, cmds)
	if err == nil {
		root.SetArgs(args)
		err = root.ExecuteContext(ctx)
		// Closing unloads the models of the run, which a cancelled context
		// must not stop: the command is done.
		err = errors.Join(err, c.Close(context.WithoutCancel(ctx)))
	}
	if err != nil {
		fmt.Fprintln(c.Err, "Error:", err)
	}
	return err
}
