// Package clitest runs the command line in the tests of the resource
// packages: the real root over the commands of a resource, on a mocks.MockAPI
// instead of a modelrunner with models.
package clitest

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/mock"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/mocks"
)

// NewAPI is a mock of the API that every run may close.
func NewAPI(t *testing.T) *mocks.MockAPI {
	t.Helper()
	api := mocks.NewMockAPI(t)
	api.EXPECT().Close(mock.Anything).Return(nil).Maybe()
	return api
}

// Run runs the command line args with the commands resource builds, on api,
// with stdin as standard input. It returns what was printed to stdout and
// stderr and the error of the run.
func Run(t *testing.T, api modelrunner.API, resource func(c *cli.CLI) []cli.Command, stdin string, args ...string) (string, string, error) {
	t.Helper()
	var out, errOut bytes.Buffer
	c := cli.New(strings.NewReader(stdin), &out, &errOut)
	c.Open = func(context.Context, modelrunner.Options) (modelrunner.API, error) { return api, nil }
	err := cli.Execute(context.Background(), c, resource(c), args)
	return out.String(), errOut.String(), err
}
