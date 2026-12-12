// Command runner is the modelrunner command line: it runs cli.Execute with
// every resource of cmd/cli/commands.
package main

import (
	"context"
	"os"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/commands"
)

func main() {
	c := cli.New(os.Stdin, os.Stdout, os.Stderr)
	// The process's own context: main is where it starts.
	if err := cli.Execute(context.Background(), c, commands.All(c), os.Args[1:]); err != nil {
		os.Exit(1)
	}
}
