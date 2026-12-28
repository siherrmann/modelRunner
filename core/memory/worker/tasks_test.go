package worker

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestBuildToolTasks(t *testing.T) {
	t.Run("calls and sources of one task are merged without repeats", func(t *testing.T) {
		s := BuildToolTasks("p", []Trace{
			{Seq: 1, Task: "List  files", Call: "ls", Class: models.ClassOK, Refs: []uint64{3, 1}},
			{Seq: 2, Task: "list files", Call: "ls", Class: models.ClassOK, Refs: []uint64{1, 2}},
			{Seq: 3, Task: "list files", Call: "dir", Class: models.ClassOK, Bad: true},
		}, 0, 0, 1)
		require.Len(t, s.Items, 1)
		assert.Equal(t, TaskItem{ID: TaskID("list files"), Task: "List  files", Accept: []string{"ls"}, Sources: []uint64{1, 2, 3}, Seq: 1}, s.Items[0])
	})
}

func TestExtractCall(t *testing.T) {
	for name, tc := range map[string]struct{ answer, want string }{
		"a plain call":                     {" ls -la ", "ls -la"},
		"a fence with a language":          {"```bash\nls -la\n```", "ls -la"},
		"a shell prompt":                   {"$ ls", "ls"},
		"inline code":                      {"`ls`", "ls"},
		"text after the call is ignored":   {"ls\nThis lists the files.", "ls"},
		"empty lines before the call":      {"```\n\n  ls\n```", "ls"},
		"an empty answer holds no call":    {" \n ", ""},
		"an empty fence holds no call":     {"```\n```", ""},
		"spaces do not make another call":  {"grep   -n  x", "grep -n x"},
		"spaces inside quotes are content": {"grep 'a  b' x", "grep 'a  b' x"},
	} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, tc.want, ExtractCall(tc.answer)) })
	}
}

func TestTaskSet_Solved(t *testing.T) {
	t.Run("a set of an unknown kind solves nothing", func(t *testing.T) {
		assert.False(t, (&TaskSet{Kind: "other"}).Solved(TaskItem{Accept: []string{"ls"}}, "ls"))
	})
	t.Run("an overview question without required strings is never solved", func(t *testing.T) {
		assert.False(t, (&TaskSet{Kind: TaskOverview}).Solved(TaskItem{}, "anything"))
	})
}

func TestTaskSet_Save(t *testing.T) {
	s := toolSetOf(t, 1, 1)
	t.Run("an empty set is refused", func(t *testing.T) {
		assert.ErrorContains(t, (&TaskSet{ID: "x"}).Save(t.TempDir()), "no items")
	})
	t.Run("a file in place of the directory is an error", func(t *testing.T) {
		dir := t.TempDir()
		fileAt(t, dir, "tasks")
		assert.Error(t, s.Save(dir))
	})
	t.Run("a failed write leaves no set", func(t *testing.T) {
		dir := t.TempDir()
		dirAt(t, dir, "tasks", s.ID+".json.tmp")
		assert.Error(t, s.Save(dir))
		assert.Empty(t, TaskSetIDs(dir, TaskTools))
	})
}

func TestLoadTaskSet(t *testing.T) {
	t.Run("a missing set", func(t *testing.T) {
		_, err := LoadTaskSet(t.TempDir(), "x")
		assert.ErrorIs(t, err, os.ErrNotExist)
	})
	t.Run("a damaged file", func(t *testing.T) {
		dir := t.TempDir()
		fileAt(t, dir, "tasks", "x.json")
		_, err := LoadTaskSet(dir, "x")
		assert.Error(t, err)
	})
}

func TestTaskSetIDs(t *testing.T) {
	t.Run("the kinds are kept apart", func(t *testing.T) {
		dir := t.TempDir()
		tools := toolSetOf(t, 1, 1)
		over := NewOverviewTasks("p", 1, []TaskItem{{Task: "q", Accept: []string{"a"}}})
		require.NoError(t, tools.Save(dir))
		require.NoError(t, over.Save(dir))
		assert.Equal(t, []string{tools.ID}, TaskSetIDs(dir, TaskTools))
		assert.Equal(t, []string{over.ID}, TaskSetIDs(dir, TaskOverview))
	})
}

func Test_removeTaskSet(t *testing.T) {
	t.Run("a set that is gone already is no error", func(t *testing.T) { assert.NoError(t, removeTaskSet(t.TempDir(), "x")) })
	t.Run("a set that cannot be removed is an error", func(t *testing.T) {
		dir := t.TempDir()
		fileAt(t, dir, "tasks", "x.json", "inside")
		t.Cleanup(func() { _ = os.Chmod(filepath.Join(dir, "tasks", "x.json"), 0o700) }) // removeTaskSet took the search permission; the cleanup needs it
		assert.Error(t, removeTaskSet(dir, "x"))
	})
}

func TestDropTaskSetsAfter(t *testing.T) {
	t.Run("sets of both kinds go, the epoch itself stays", func(t *testing.T) {
		dir := t.TempDir()
		keep, gone := toolSetOf(t, 5, 1), toolSetOf(t, 6, 2)
		over := NewOverviewTasks("p", 7, []TaskItem{{Task: "q", Accept: []string{"a"}}})
		for _, s := range []*TaskSet{keep, gone, over} {
			require.NoError(t, s.Save(dir))
		}
		ids, err := DropTaskSetsAfter(dir, 5)
		require.NoError(t, err)
		assert.Equal(t, []string{gone.ID, over.ID}, ids)
		assert.Equal(t, []string{keep.ID}, TaskSetIDs(dir, TaskTools))
	})
	t.Run("a set whose epoch cannot be read is an error", func(t *testing.T) {
		dir := t.TempDir()
		fileAt(t, dir, "tasks", "tools-x.json")
		_, err := DropTaskSetsAfter(dir, 5)
		assert.Error(t, err)
	})
}

func TestDropTaskSetsWith(t *testing.T) {
	t.Run("only sets based on a removed block go, a damaged one is passed over", func(t *testing.T) {
		dir := t.TempDir()
		keep, gone := toolSetOf(t, 5, 1), toolSetOf(t, 5, 2, 3)
		require.NoError(t, keep.Save(dir))
		require.NoError(t, gone.Save(dir))
		broken := fileAt(t, dir, "tasks", "tools-x.json")
		ids, err := DropTaskSetsWith(dir, map[models.Ref]bool{3: true})
		require.NoError(t, err)
		assert.Equal(t, []string{gone.ID}, ids)
		assert.FileExists(t, filepath.Join(dir, "tasks", keep.ID+".json"))
		assert.FileExists(t, broken)
	})
}
