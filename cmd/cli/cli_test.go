package cli

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/pflag"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/mocks"
	"github.com/siherrmann/modelrunner/model"
)

// errTest is the error the failing commands of the tests return.
var errTest = errors.New("test error")

// text is a result that prints as its text.
type text string

// String is the text.
func (t text) String() string { return string(t) }

// table is a result with a table and keys.
type table [][]string

// Columns are the two columns of the table.
func (table) Columns() []string { return []string{"id", "name"} }

// Rows are the rows.
func (t table) Rows() [][]string { return t }

// Keys are the first cells.
func (t table) Keys() []string {
	var keys []string
	for _, r := range t {
		keys = append(keys, r[0])
	}
	return keys
}

// testCLI is a CLI with the defaults of its flags that writes to the two
// buffers it returns and opens no modelrunner.
func testCLI(t *testing.T) (*CLI, *bytes.Buffer, *bytes.Buffer) {
	t.Helper()
	var out, errOut bytes.Buffer
	c := New(strings.NewReader("from stdin"), &out, &errOut)
	c.addFlags(pflag.NewFlagSet("test", pflag.ContinueOnError))
	c.Open = func(context.Context, modelrunner.Options) (modelrunner.API, error) {
		t.Fatal("the test opened a modelrunner")
		return nil, nil
	}
	return c, &out, &errOut
}

// mockAPI makes c open a mock of the API and returns it.
func mockAPI(t *testing.T, c *CLI) *mocks.MockAPI {
	t.Helper()
	api := mocks.NewMockAPI(t)
	c.Open = func(context.Context, modelrunner.Options) (modelrunner.API, error) { return api, nil }
	return api
}

func TestNew(t *testing.T) {
	t.Run("prints tables and opens the real modelrunner", func(t *testing.T) {
		c := New(nil, nil, nil)
		assert.Equal(t, OUTPUT_TABLE, c.Output)
		api, err := c.Open(context.Background(), modelrunner.Options{})
		require.NoError(t, err)
		assert.IsType(t, &modelrunner.ModelRunner{}, api)
		require.NoError(t, api.Close(context.Background()))
	})
}

func TestCLI_addFlags(t *testing.T) {
	t.Run("registers the global flags with their defaults", func(t *testing.T) {
		c := New(nil, nil, nil)
		f := pflag.NewFlagSet("test", pflag.ContinueOnError)
		c.addFlags(f)
		require.NoError(t, f.Parse([]string{"-p", "cpu", "--memory-dir", "/m", "-o", "json", "--chunk-store-max-gb", "2"}))
		assert.Equal(t, "cpu", c.Platform)
		assert.Equal(t, "/m", c.MemoryDir)
		assert.Equal(t, OUTPUT_JSON, c.Output)
		assert.Equal(t, 2.0, c.ChunkStoreMaxGB)
		assert.Equal(t, "ram", c.Offload)
		assert.Equal(t, "background", c.QoS)
		assert.Equal(t, "memory", c.KVOffload)
	})
}

func TestCLI_check(t *testing.T) {
	t.Run("a known output format passes", func(t *testing.T) {
		c, _, _ := testCLI(t)
		assert.NoError(t, c.check())
	})
	t.Run("an unknown output format fails", func(t *testing.T) {
		c, _, _ := testCLI(t)
		c.Output = "yaml"
		assert.ErrorIs(t, c.check(), ErrOutput)
	})
}

func TestCLI_options(t *testing.T) {
	t.Run("the flags become the options", func(t *testing.T) {
		c, _, _ := testCLI(t)
		c.Platform, c.Offload, c.QoS, c.KVOffload = "cpu", "disk", "high", "disk"
		c.GPULimitMB, c.ChunkStore, c.ChunkStoreMaxGB, c.ChunkStoreHostMB = 512, "/c", 1, 3
		c.MemoryDir, c.Verbose = "/m", true
		o, err := c.options()
		require.NoError(t, err)
		assert.Equal(t, modelrunner.Options{
			Platform: gpuer.PLATFORM_CPU, Offload: core.OFFLOAD_DISK, QoS: backend.QO_S_HIGH, GPULimitMB: 512,
			KVOffload: core.KV_OFFLOAD_DISK, ChunkStoreDir: "/c", ChunkStoreMaxBytes: 1 << 30, ChunkStoreHostBytes: 3 << 20,
			MemoryDir: "/m", Verbose: true,
		}, o)
	})
	t.Run("the kv cache may live in host memory", func(t *testing.T) {
		c, _, _ := testCLI(t)
		c.Platform, c.Offload, c.QoS, c.KVOffload = "cpu", "ram", "default", "ram"
		o, err := c.options()
		require.NoError(t, err)
		assert.Equal(t, core.KV_OFFLOAD_RAM, o.KVOffload)
	})
	for name, set := range map[string]func(c *CLI){
		"an unknown platform":   func(c *CLI) { c.Platform = "tpu" },
		"an unknown offload":    func(c *CLI) { c.Offload = "tape" },
		"an unknown qos":        func(c *CLI) { c.QoS = "urgent" },
		"an unknown kv offload": func(c *CLI) { c.KVOffload = "flash" },
	} {
		t.Run(name+" is invalid", func(t *testing.T) {
			c, _, _ := testCLI(t)
			set(c)
			_, err := c.options()
			assert.ErrorIs(t, err, model.ErrInvalid)
		})
	}
}

func TestCLI_API(t *testing.T) {
	t.Run("opens the modelrunner once", func(t *testing.T) {
		c, _, _ := testCLI(t)
		opened := 0
		api := mocks.NewMockAPI(t)
		c.Open = func(_ context.Context, o modelrunner.Options) (modelrunner.API, error) {
			opened++
			assert.Equal(t, "/m", o.MemoryDir)
			return api, nil
		}
		c.MemoryDir = "/m"
		for range 2 {
			got, err := c.API(context.Background())
			require.NoError(t, err)
			assert.Same(t, api, got)
		}
		assert.Equal(t, 1, opened)
	})
	t.Run("invalid flags open nothing", func(t *testing.T) {
		c, _, _ := testCLI(t)
		c.Platform = "tpu"
		_, err := c.API(context.Background())
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
	t.Run("the error of the open is returned", func(t *testing.T) {
		c, _, _ := testCLI(t)
		c.Open = func(context.Context, modelrunner.Options) (modelrunner.API, error) { return nil, errTest }
		_, err := c.API(context.Background())
		assert.ErrorIs(t, err, errTest)
	})
}

func TestCLI_Load(t *testing.T) {
	ctx := context.Background()
	t.Run("creates the model and returns its id", func(t *testing.T) {
		c, _, _ := testCLI(t)
		api := mockAPI(t, c)
		m := &model.Model{Kind: model.KIND_COMPLETION, Path: "/m/qwen.gguf"}
		api.EXPECT().CreateModel(ctx, m).Return(&model.Model{ID: "qwen"}, nil)
		got, id, err := c.Load(ctx, m)
		require.NoError(t, err)
		assert.Same(t, api, got)
		assert.Equal(t, "qwen", id)
	})
	t.Run("the error of the create is returned", func(t *testing.T) {
		c, _, _ := testCLI(t)
		api := mockAPI(t, c)
		api.EXPECT().CreateModel(ctx, mock.Anything).Return(nil, errTest)
		_, _, err := c.Load(ctx, &model.Model{})
		assert.ErrorIs(t, err, errTest)
	})
}

func TestCLI_Close(t *testing.T) {
	ctx := context.Background()
	t.Run("closes the modelrunner it opened", func(t *testing.T) {
		c, _, _ := testCLI(t)
		api := mockAPI(t, c)
		api.EXPECT().Close(ctx).Return(errTest).Once()
		_, err := c.API(ctx)
		require.NoError(t, err)
		assert.ErrorIs(t, c.Close(ctx), errTest)
		assert.NoError(t, c.Close(ctx), "a second close closes nothing")
	})
	t.Run("a run that opened nothing closes nothing", func(t *testing.T) {
		c, _, _ := testCLI(t)
		assert.NoError(t, c.Close(ctx))
	})
}

func TestCLI_Streaming(t *testing.T) {
	t.Run("only a table streams", func(t *testing.T) {
		c, _, _ := testCLI(t)
		assert.True(t, c.Streaming())
		c.Output = OUTPUT_JSON
		assert.False(t, c.Streaming())
	})
}

func TestCLI_Text(t *testing.T) {
	t.Run("the value of the flag", func(t *testing.T) {
		c, _, _ := testCLI(t)
		got, err := c.Text("hi", false)
		require.NoError(t, err)
		assert.Equal(t, "hi", got)
	})
	t.Run("standard input with stdin", func(t *testing.T) {
		c, _, _ := testCLI(t)
		got, err := c.Text("", true)
		require.NoError(t, err)
		assert.Equal(t, "from stdin", got)
	})
	t.Run("both is invalid", func(t *testing.T) {
		c, _, _ := testCLI(t)
		_, err := c.Text("hi", true)
		assert.ErrorIs(t, err, model.ErrInvalid)
	})
}

func TestWriteFile(t *testing.T) {
	t.Run("writes the file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "a.png")
		require.NoError(t, WriteFile(p, []byte("png")))
		b, err := os.ReadFile(p)
		require.NoError(t, err)
		assert.Equal(t, "png", string(b))
	})
	t.Run("a folder that does not exist fails with the path", func(t *testing.T) {
		err := WriteFile(filepath.Join(t.TempDir(), "no", "a.png"), nil)
		assert.ErrorContains(t, err, "a.png")
	})
}

func TestModelFlags(t *testing.T) {
	t.Run("loads the model the flags name", func(t *testing.T) {
		var m model.Model
		f := pflag.NewFlagSet("test", pflag.ContinueOnError)
		ModelFlags(f, &m)
		require.NoError(t, f.Parse([]string{"-m", "/m/a.gguf", "--adapter", "/a.safetensors", "--adapter-scale", "0.5"}))
		assert.Equal(t, model.Model{Path: "/m/a.gguf", Adapter: "/a.safetensors", AdapterScale: 0.5}, m)
	})
}

func TestCompletionFlags(t *testing.T) {
	t.Run("loads the language model the flags name", func(t *testing.T) {
		var m model.Model
		f := pflag.NewFlagSet("test", pflag.ContinueOnError)
		CompletionFlags(f, &m)
		require.NoError(t, f.Parse([]string{"--projector", "/p.gguf", "--draft-head", "/mtp.gguf", "-w", "q4_k", "-k", "fp32", "--pinned-ratio", "0.25", "--context-length", "4096", "--block-size", "32", "--block-steps", "8"}))
		assert.Equal(t, model.Model{Projector: "/p.gguf", DraftHead: "/mtp.gguf", WeightQuant: "q4_k", KVQuant: "fp32", PinnedRatio: 0.25, ContextLength: 4096, BlockSize: 32, BlockSteps: 8}, m)
	})
}

func TestDone_String(t *testing.T) {
	t.Run("verb in the past, kind and key", func(t *testing.T) {
		assert.Equal(t, "deleted principal team", Done{Verb: Delete, Kind: "principal", Key: "team"}.String())
		assert.Equal(t, "resumed rollback", Done{Verb: Resume, Kind: "rollback"}.String())
	})
}

func TestDone_Keys(t *testing.T) {
	t.Run("the key, or none", func(t *testing.T) {
		assert.Equal(t, []string{"team"}, Done{Key: "team"}.Keys())
		assert.Nil(t, Done{}.Keys())
	})
}

func TestPrint(t *testing.T) {
	rows := table{{"a", "first"}, {"b", "second"}}
	t.Run("a table as aligned columns", func(t *testing.T) {
		c, out, _ := testCLI(t)
		require.NoError(t, Print(c, rows))
		assert.Equal(t, "ID  NAME\na   first\nb   second\n", out.String())
	})
	t.Run("a text with a line break at the end", func(t *testing.T) {
		c, out, _ := testCLI(t)
		require.NoError(t, Print(c, text("hello")))
		assert.Equal(t, "hello\n", out.String())
	})
	t.Run("anything else as JSON", func(t *testing.T) {
		c, out, _ := testCLI(t)
		require.NoError(t, Print(c, map[string]int{"n": 1}))
		assert.JSONEq(t, `{"n": 1}`, out.String())
	})
	t.Run("json prints the value", func(t *testing.T) {
		c, out, _ := testCLI(t)
		c.Output = OUTPUT_JSON
		require.NoError(t, Print(c, rows))
		assert.JSONEq(t, `[["a","first"],["b","second"]]`, out.String())
	})
	t.Run("id prints the keys", func(t *testing.T) {
		c, out, _ := testCLI(t)
		c.Output = OUTPUT_ID
		require.NoError(t, Print(c, rows))
		assert.Equal(t, "a\nb\n", out.String())
	})
	t.Run("id of a result without keys fails", func(t *testing.T) {
		c, _, _ := testCLI(t)
		c.Output = OUTPUT_ID
		assert.ErrorIs(t, Print(c, text("x")), ErrOutput)
	})
}

func Test_printJSON(t *testing.T) {
	t.Run("indented", func(t *testing.T) {
		var b bytes.Buffer
		require.NoError(t, printJSON(&b, map[string]int{"n": 1}))
		assert.Equal(t, "{\n  \"n\": 1\n}\n", b.String())
	})
}

func Test_printTable(t *testing.T) {
	t.Run("a cell with a tab or line break stays in its column", func(t *testing.T) {
		var b bytes.Buffer
		require.NoError(t, printTable(&b, table{{"a", "x\ty\nz"}}))
		assert.Equal(t, "ID  NAME\na   x y z\n", b.String())
	})
	t.Run("a table without rows prints nothing", func(t *testing.T) {
		var b bytes.Buffer
		require.NoError(t, printTable(&b, table{}))
		assert.Empty(t, b.String())
	})
}
