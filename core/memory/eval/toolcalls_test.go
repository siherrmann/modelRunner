package eval

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_normArg(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{" ./a/b/ ", "a/b"},
		{"`x.go`", "x.go"},
		{"'dir'", "dir"},
		{"plain", "plain"},
	} {
		t.Run(c.in, func(t *testing.T) {
			assert.Equal(t, c.want, normArg(c.in))
		})
	}
}

func TestToolTask_Score(t *testing.T) {
	read := &ToolCmd{Bin: "go tool miner", Path: "query file"}
	open := &ToolCmd{Bin: "file", Path: "open"}
	task := ToolTask{Want: []Want{{Cmd: "go tool miner query file", Arg0: []string{"a/b.go"}}, {Cmd: "file open", Arg0: []string{"b.go"}}}}
	for _, c := range []struct {
		name             string
		call             ToolCall
		valid            bool
		wv, wtool, wargs bool
	}{
		{"invalid", ToolCall{Cmd: read, Pos: []string{"a/b.go"}}, false, false, false, false},
		{"no command", ToolCall{}, true, false, false, false},
		{"another tool", ToolCall{Cmd: &ToolCmd{Bin: "go tool miner", Path: "list"}, Pos: []string{"a/b.go"}}, true, true, false, false},
		{"the right tool without argument", ToolCall{Cmd: read}, true, true, true, false},
		{"the right tool and argument", ToolCall{Cmd: read, Pos: []string{"./a/b.go"}}, true, true, true, true},
		{"the second accepted call", ToolCall{Cmd: open, Pos: []string{"`b.go`"}}, true, true, true, true},
		{"the right tool and a wrong argument", ToolCall{Cmd: open, Pos: []string{"c.go"}}, true, true, true, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			v, tool, args := task.Score(c.call, c.valid)
			assert.Equal(t, []bool{c.wv, c.wtool, c.wargs}, []bool{v, tool, args})
		})
	}
}

func TestToolTasks(t *testing.T) {
	r, err := LoadRepo(fakeRepo(t), RepoDirs, nil)
	require.NoError(t, err)
	t.Run("every kind with truth from the repository", func(t *testing.T) {
		ts := ToolTasks(r, 2, 1)
		kinds := map[string]int{}
		for _, x := range ts {
			kinds[x.Kind]++
			assert.NotEmpty(t, x.Want, x.ID)
		}
		for _, k := range []string{"read-file", "imports", "outline", "fn-by-name", "search-string", "open-defining-file", "read-defining-file", "list-package", "test-file"} {
			assert.Greater(t, kinds[k], 0, k)
		}
		for _, x := range ts {
			if x.Kind == "test-file" {
				assert.Equal(t, "core/memory/store/storeengine_test.go", x.Want[0].Arg0[0])
				assert.True(t, x.Knowledge)
			}
		}
		assert.Equal(t, ts, ToolTasks(r, 2, 1), "deterministic per seed")
	})
	t.Run("no tasks per kind", func(t *testing.T) {
		assert.Empty(t, ToolTasks(r, 0, 1))
	})
}
