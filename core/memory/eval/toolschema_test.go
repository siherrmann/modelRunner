package eval

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// minerCmds parses MINER_TOOL and FILE_TOOL.
func minerCmds(t *testing.T) []*ToolCmd {
	t.Helper()
	d := t.TempDir()
	putFile(t, d, "miner.tool", MINER_TOOL)
	putFile(t, d, "file.tool", FILE_TOOL)
	a, err := ParseTool(filepath.Join(d, "miner.tool"))
	require.NoError(t, err)
	b, err := ParseTool(filepath.Join(d, "file.tool"))
	require.NoError(t, err)
	return append(a, b...)
}

func TestParseTool(t *testing.T) {
	t.Run("commands with tier, uses, asks and arguments", func(t *testing.T) {
		cmds := minerCmds(t)
		require.Len(t, cmds, 8)
		c := cmds[0]
		assert.Equal(t, "go tool miner", c.Bin)
		assert.Equal(t, "query file", c.Path)
		assert.Equal(t, "print a file", c.Doc)
		assert.Equal(t, "listed", c.Tier)
		assert.Equal(t, []string{"reading a file"}, c.Uses)
		assert.Equal(t, []string{"Show me FILE"}, c.Asks)
		require.Len(t, c.Args, 4)
		assert.Equal(t, ToolArg{Name: "filepath", Type: "path", Req: true, Pos: true}, c.Args[0])
		assert.Equal(t, ToolArg{Name: "from", Type: "int", Flag: "--from", Short: "-f"}, c.Args[1])
		assert.Equal(t, "hidden", cmds[6].Tier)
		assert.Equal(t, "file", cmds[7].Bin)
	})
	t.Run("lines before the first command and malformed arguments are ignored", func(t *testing.T) {
		d := t.TempDir()
		putFile(t, d, "x.tool", "rem tier=listed\nuse nothing\nask nothing\narg early path\nbin b\ncmd c : doc\narg lonely\nrem other\nxyz\n")
		cmds, err := ParseTool(filepath.Join(d, "x.tool"))
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Empty(t, cmds[0].Args)
		assert.Empty(t, cmds[0].Tier)
	})
	t.Run("a missing file", func(t *testing.T) {
		_, err := ParseTool(filepath.Join(t.TempDir(), "none.tool"))
		assert.Error(t, err)
	})
}

func TestToolCmd_Synopsis(t *testing.T) {
	t.Run("required, optional, bool and valued arguments", func(t *testing.T) {
		c := &ToolCmd{Bin: "go tool miner", Path: "query file", Doc: "print a file", Args: []ToolArg{
			{Name: "filepath", Type: "path", Req: true, Pos: true}, {Name: "more", Type: "path", Pos: true},
			{Name: "raw", Type: "bool", Flag: "--raw"}, {Name: "limit", Type: "int", Flag: "--limit"}}}
		assert.Equal(t, "go tool miner query file <filepath> [more] [--raw] [--limit I]  -- print a file", c.Synopsis())
	})
}

func TestSplitArgs(t *testing.T) {
	for _, c := range []struct {
		name string
		in   string
		want []string
	}{
		{"words", "a  b\tc", []string{"a", "b", "c"}},
		{"double quotes", `x "a b" y`, []string{"x", "a b", "y"}},
		{"single quotes and an empty argument", `'' 'c d'`, []string{"", "c d"}},
		{"nothing", "  ", nil},
		{"quote inside a word", `ab"c d"e`, []string{"abc de"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, SplitArgs(c.in))
		})
	}
}

func TestParseCall(t *testing.T) {
	cmds := minerCmds(t)
	for _, c := range []struct {
		name, answer string
		ok           bool
		why          string
		cmd          string
		pos          []string
		flags        map[string]string
	}{
		{"a valid call with flags", "go tool miner query file a/b.go --limit 3 -f 2 --raw", true, "", "query file", []string{"a/b.go"}, map[string]string{"--limit": "3", "--from": "2", "--raw": "true"}},
		{"in a code fence with a prompt", "Sure:\n`$ go tool miner list core`", true, "", "list", []string{"core"}, map[string]string{}},
		{"in execute tags", "<execute>file open x.go</execute>", true, "", "open", []string{"x.go"}, map[string]string{}},
		{"an optional positional", "go tool miner list", true, "", "list", nil, map[string]string{}},
		{"a text argument takes the rest", "go tool miner query search a b c", true, "", "query search", []string{"a", "b", "c"}, map[string]string{}},
		{"an unknown flag", "go tool miner query file a.go --bogus", false, "unknown flag --bogus", "query file", []string{"a.go"}, map[string]string{}},
		{"a flag without value", "go tool miner query file a.go --limit", false, "flag without value --limit", "query file", []string{"a.go"}, map[string]string{}},
		{"a missing argument", "go tool miner query file", false, "missing required argument", "query file", nil, map[string]string{}},
		{"too many arguments", "go tool miner query file a.go b.go", false, "too many arguments", "query file", []string{"a.go", "b.go"}, map[string]string{}},
	} {
		t.Run(c.name, func(t *testing.T) {
			call, ok, why := ParseCall(cmds, c.answer)
			assert.Equal(t, c.ok, ok)
			assert.Equal(t, c.why, why)
			require.NotNil(t, call.Cmd)
			assert.Equal(t, c.cmd, call.Cmd.Path)
			assert.Equal(t, c.pos, call.Pos)
			assert.Equal(t, c.flags, call.Flags)
		})
	}
	t.Run("no tool command line", func(t *testing.T) {
		call, ok, why := ParseCall(cmds, "  I would open the file.  ")
		assert.False(t, ok)
		assert.Equal(t, "no tool command line", why)
		assert.Nil(t, call.Cmd)
		assert.Equal(t, "I would open the file.", call.Raw)
	})
	t.Run("the longest command wins", func(t *testing.T) {
		call, ok, _ := ParseCall(cmds, "go tool miner query imports a.go")
		require.True(t, ok)
		assert.Equal(t, "query imports", call.Cmd.Path)
	})
}
