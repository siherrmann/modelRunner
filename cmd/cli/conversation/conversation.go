// Package conversation is the conversation resource of the command line:
// the one endless conversation of a user with the memory (--memory-dir).
// delete conversation deletes it exactly.
package conversation

import (
	"context"

	"github.com/siherrmann/modelrunner/cmd/cli"
)

// Resource is the commands of the conversation resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	return []cli.Command{del()}
}

// del is delete conversation: a user's conversation deleted exactly.
func del() cli.Command {
	return cli.Command{
		Verb:  cli.Delete,
		Kind:  "conversation",
		Key:   "USER",
		Short: "Delete the conversation of a user exactly",
		Long: "Deletes the endless conversation of USER: its blocks, indexes, token log and the copies it promoted. " +
			"What the user wrote into groups stays there, attributed; create rollback --contributor removes it.",
		Example: cli.Self + " delete conversation alice --memory-dir ./mem",
		Run: func(ctx context.Context, c *cli.CLI, user string) (any, error) {
			api, err := c.API(ctx)
			if err != nil {
				return nil, err
			}
			return nil, api.DeleteConversation(ctx, user)
		},
	}
}
