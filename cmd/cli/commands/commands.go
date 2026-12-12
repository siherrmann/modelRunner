// Package commands assembles the resources of the command line for
// cmd/runner: every resource package's commands, in the order of the help.
package commands

import (
	"slices"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/cmd/cli/adapter"
	"github.com/siherrmann/modelrunner/cmd/cli/audit"
	"github.com/siherrmann/modelrunner/cmd/cli/chat"
	"github.com/siherrmann/modelrunner/cmd/cli/checkpoint"
	"github.com/siherrmann/modelrunner/cmd/cli/choice"
	"github.com/siherrmann/modelrunner/cmd/cli/classification"
	"github.com/siherrmann/modelrunner/cmd/cli/completion"
	"github.com/siherrmann/modelrunner/cmd/cli/conversation"
	"github.com/siherrmann/modelrunner/cmd/cli/embedding"
	"github.com/siherrmann/modelrunner/cmd/cli/extraction"
	"github.com/siherrmann/modelrunner/cmd/cli/image"
	"github.com/siherrmann/modelrunner/cmd/cli/member"
	memorycmd "github.com/siherrmann/modelrunner/cmd/cli/memory"
	modelcmd "github.com/siherrmann/modelrunner/cmd/cli/model"
	"github.com/siherrmann/modelrunner/cmd/cli/monitor"
	"github.com/siherrmann/modelrunner/cmd/cli/outcome"
	"github.com/siherrmann/modelrunner/cmd/cli/prediction"
	"github.com/siherrmann/modelrunner/cmd/cli/predictor"
	"github.com/siherrmann/modelrunner/cmd/cli/principal"
	"github.com/siherrmann/modelrunner/cmd/cli/ranking"
	"github.com/siherrmann/modelrunner/cmd/cli/rollback"
	"github.com/siherrmann/modelrunner/cmd/cli/segmentation"
	"github.com/siherrmann/modelrunner/cmd/cli/speech"
	"github.com/siherrmann/modelrunner/cmd/cli/stat"
	"github.com/siherrmann/modelrunner/cmd/cli/token"
	"github.com/siherrmann/modelrunner/cmd/cli/transcription"
	"github.com/siherrmann/modelrunner/cmd/cli/voice"
)

// All is the commands of every resource for the run c, one line per resource:
// the model, the results of running one, training, the endless memory, and
// the chat workflow.
func All(c *cli.CLI) []cli.Command {
	return slices.Concat(
		modelcmd.Resource(c),
		token.Resource(c),
		completion.Resource(c),
		image.Resource(c),
		transcription.Resource(c),
		speech.Resource(c),
		voice.Resource(c),
		embedding.Resource(c),
		ranking.Resource(c),
		classification.Resource(c),
		extraction.Resource(c),
		segmentation.Resource(c),
		prediction.Resource(c),
		predictor.Resource(c),
		adapter.Resource(c),
		choice.Resource(c),
		principal.Resource(c),
		member.Resource(c),
		conversation.Resource(c),
		audit.Resource(c),
		rollback.Resource(c),
		outcome.Resource(c),
		checkpoint.Resource(c),
		monitor.Resource(c),
		stat.Resource(c),
		memorycmd.Resource(c),
		chat.Resource(c),
	)
}
