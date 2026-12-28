// Package cli is the modelrunner command line, verb first: VERB KIND [KEY]
// [flags]. The key is the one positional argument, everything else is a flag;
// the direct verb chat is a workflow of its own and takes no kind. It talks to
// modelrunner only through the facade (modelrunner.API) and the model objects
// (package model).
//
// The core is this package: the verbs (verbs.go), the shared state of one run
// (CLI: the global flags and the modelrunner.API, opened once on first use),
// a resource's command for one verb (Command), the output (-o table|json|id,
// Print) and the cobra tree built from the commands (root.go). Every resource
// is a package cli/<resource>/, and cli/commands assembles them for
// cmd/runner.
//
// # How to port a resource
//
// A resource package cli/<resource>/ has:
//
//   - one source file <resource>.go with func Resource(c *cli.CLI) []cli.Command,
//     one Command per verb in the order Create, Update, Delete, Get, List, then
//     the resource's own verbs. Kind is the resource singular, Key names the
//     positional argument, every other input is a flag registered in Flags on
//     variables local to Resource, so every run gets fresh flags. A required
//     flag is marked with cobra.MarkFlagRequired.
//   - a command that runs a model takes --model PATH and the load flags of
//     ModelFlags; Run loads it with c.Load, which creates the model for this
//     run (Close deletes it again with the API), then makes the one call.
//   - Run calls one facade method and returns its result. A command without
//     a result of its own returns nil: the core prints what was done (Done).
//     Errors are returned, never printed. What a streaming call emits goes to
//     c.Out as it comes only with -o table (c.Streaming).
//   - the result types: a model object or a slice of them is wrapped in a
//     named type of the package that keeps its JSON form and adds the table
//     (Columns and Rows, or String for a text) and the keys (Keys) for -o id.
//     Without them Print falls back to JSON.
//   - <resource>_test.go in the package itself, every command through the real
//     root (clitest.Run) on a mocks.MockAPI, every output mode at least once.
//   - in cli/commands: one line in All.
package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/model"
)

// Self is the name of this command line, as the help and the examples call
// it.
const Self = "runner"

// The output formats of -o.
const (
	OUTPUT_TABLE = "table"
	OUTPUT_JSON  = "json"
	OUTPUT_ID    = "id"
)

// Outputs are the output formats -o accepts.
var Outputs = []string{OUTPUT_TABLE, OUTPUT_JSON, OUTPUT_ID}

// ErrOutput is wrapped by the errors of Print: the result cannot be printed
// in the output format asked for.
var ErrOutput = errors.New("output")

// CLI is the shared state of one run of the command line: the global flags
// and the modelrunner of the run, opened on first use and closed by Close.
type CLI struct {
	// In, Out and Err are standard input (what --stdin reads), where results
	// go and where errors and progress go.
	In       io.Reader
	Out, Err io.Writer
	// Open opens the modelrunner of the run: modelrunner.Open, which a test
	// replaces with one that returns a mock.
	Open func(ctx context.Context, o modelrunner.Options) (modelrunner.API, error)

	// The global flags (addFlags).
	Platform         string
	Offload          string
	QoS              string
	GPULimitMB       int
	KVOffload        string
	ChunkStore       string
	ChunkStoreMaxGB  float64
	ChunkStoreHostMB int
	ChunkStoreDirect bool
	MemoryDir        string
	Verbose          bool
	Output           string

	api modelrunner.API
}

// New is the CLI of one run that reads in and writes to out and errOut and
// opens the real modelrunner.
func New(in io.Reader, out, errOut io.Writer) *CLI {
	return &CLI{
		In: in, Out: out, Err: errOut, Output: OUTPUT_TABLE,
		Open: func(ctx context.Context, o modelrunner.Options) (modelrunner.API, error) {
			return modelrunner.Open(ctx, o)
		},
	}
}

// addFlags registers the global flags on f: the device and where what does
// not fit on it lives, the KV chunk store, the memory folder, --verbose and -o.
func (c *CLI) addFlags(f *pflag.FlagSet) {
	f.StringVarP(&c.Platform, "platform", "p", "auto", "compute backend: auto, cpu, metal, cuda, rocm")
	f.StringVar(&c.Offload, "offload", "ram", "where the weights that do not fit on the device live: ram, or disk for a scratch file the system pages in")
	f.StringVar(&c.QoS, "gpu-qos", "background", "priority of the device work: background, default, high (high can starve the window server: only on a headless machine)")
	f.IntVar(&c.GPULimitMB, "gpu-limit-mb", 0, "most device memory the models may take in MB (0: all there is); the layers beyond it stream")
	f.StringVar(&c.KVOffload, "kv-offload", "memory", "where the KV cache lives: memory (device memory), ram (host memory the device works on in place: more room for weights and context, slower) or disk (a scratch file the system pages in, only on devices that map host memory)")
	f.StringVar(&c.ChunkStore, "chunk-store", "", "folder of the persistent KV chunk store: a later run whose prompt shares a prefix loads it instead of prefilling (default off)")
	f.Float64Var(&c.ChunkStoreMaxGB, "chunk-store-max-gb", 0, "bound of the chunk store on disk in GB (0: unbounded)")
	f.IntVar(&c.ChunkStoreHostMB, "chunk-store-host-mb", 0, "host-RAM tier of the chunk store in MB")
	f.BoolVar(&c.ChunkStoreDirect, "chunk-store-direct", false, "read the chunk store unbuffered (O_DIRECT)")
	f.StringVar(&c.MemoryDir, "memory-dir", "", "folder of the endless memory the memory resources work on")
	f.BoolVarP(&c.Verbose, "verbose", "v", false, "progress of the loaders and trainers on stderr")
	f.StringVarP(&c.Output, "output", "o", OUTPUT_TABLE, "output format: "+strings.Join(Outputs, ", ")+" (id: only the keys, one per line)")
}

// check checks the global flags once they are parsed: -o must be a known
// format.
func (c *CLI) check() error {
	if !slices.Contains(Outputs, c.Output) {
		return fmt.Errorf("%w: -o %q: want one of %s", ErrOutput, c.Output, strings.Join(Outputs, ", "))
	}
	return nil
}

// options is the modelrunner.Options the global flags name.
func (c *CLI) options() (modelrunner.Options, error) {
	plat, err := gpuer.ParsePlatform(c.Platform)
	if err != nil {
		return modelrunner.Options{}, fmt.Errorf("%w: --platform %q: %w", model.ErrInvalid, c.Platform, err)
	}
	offload, err := core.ParseOffloadStorage(c.Offload)
	if err != nil {
		return modelrunner.Options{}, fmt.Errorf("%w: --offload %q: %w", model.ErrInvalid, c.Offload, err)
	}
	qos, err := backend.ParseGPUQoS(c.QoS)
	if err != nil {
		return modelrunner.Options{}, fmt.Errorf("%w: --gpu-qos %q: %w", model.ErrInvalid, c.QoS, err)
	}
	kvOffload, err := core.ParseKVOffload(c.KVOffload)
	if err != nil {
		return modelrunner.Options{}, fmt.Errorf("%w: --kv-offload: %w", model.ErrInvalid, err)
	}
	return modelrunner.Options{
		Platform:            plat,
		Offload:             offload,
		QoS:                 qos,
		GPULimitMB:          c.GPULimitMB,
		KVOffload:           kvOffload,
		ChunkStoreDir:       c.ChunkStore,
		ChunkStoreMaxBytes:  int64(c.ChunkStoreMaxGB * (1 << 30)),
		ChunkStoreHostBytes: int64(c.ChunkStoreHostMB) << 20,
		ChunkStoreDirect:    c.ChunkStoreDirect,
		MemoryDir:           c.MemoryDir,
		Verbose:             c.Verbose,
	}, nil
}

// API is the modelrunner of this run with the options the flags name, opened
// on the first call and kept until Close.
func (c *CLI) API(ctx context.Context) (modelrunner.API, error) {
	if c.api != nil {
		return c.api, nil
	}
	o, err := c.options()
	if err != nil {
		return nil, err
	}
	api, err := c.Open(ctx, o)
	if err != nil {
		return nil, err
	}
	c.api = api
	return api, nil
}

// Load opens the API and creates the model m for this run; Close deletes it
// with the API. It returns the API and the id of the model.
func (c *CLI) Load(ctx context.Context, m *model.Model) (modelrunner.API, string, error) {
	api, err := c.API(ctx)
	if err != nil {
		return nil, "", err
	}
	out, err := api.CreateModel(ctx, m)
	if err != nil {
		return nil, "", err
	}
	return api, out.ID, nil
}

// Close closes the modelrunner API opened, which deletes the models of the
// run; a run that never opened one closes nothing.
func (c *CLI) Close(ctx context.Context) error {
	if c.api == nil {
		return nil
	}
	err := c.api.Close(ctx)
	c.api = nil
	return err
}

// Streaming reports whether what a call emits goes to c.Out as it comes: only
// with -o table, so json and id print one value.
func (c *CLI) Streaming() bool { return c.Output == OUTPUT_TABLE }

// Text is the text a command takes: value, or with stdin what standard input
// holds; giving both is an error.
func (c *CLI) Text(value string, stdin bool) (string, error) {
	if !stdin {
		return value, nil
	}
	if value != "" {
		return "", fmt.Errorf("%w: give the text as a flag or with --stdin, not both", model.ErrInvalid)
	}
	b, err := io.ReadAll(c.In)
	if err != nil {
		return "", fmt.Errorf("read stdin: %w", err)
	}
	return string(b), nil
}

// WriteFile writes data to the file path (--out) for the user to keep.
func WriteFile(path string, data []byte) error {
	if err := os.WriteFile(path, data, 0o600); err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	return nil
}

// ModelFlags registers on f the flags that load a model into m: --model (the
// checkpoint, required) and what every kind shares (--adapter,
// --adapter-scale). A completion adds CompletionFlags; a resource registers
// the fields only its kind reads itself.
func ModelFlags(f *pflag.FlagSet, m *model.Model) {
	f.StringVarP(&m.Path, "model", "m", "", "the checkpoint file or folder")
	_ = cobra.MarkFlagRequired(f, "model") // fails only for a flag not registered
	f.StringVar(&m.Adapter, "adapter", "", "a low-rank adapter file the model runs with")
	f.Float32Var(&m.AdapterScale, "adapter-scale", 0, "the strength of --adapter (0: 1)")
}

// CompletionFlags registers on f the load flags of a language model into m.
func CompletionFlags(f *pflag.FlagSet, m *model.Model) {
	f.StringVar(&m.Projector, "projector", "", "the vision and audio towers of the model, an mmproj GGUF or a checkpoint folder (default: those next to the model)")
	f.StringVar(&m.DraftHead, "draft-head", "", "GGUF with the multi-token-prediction head of the model, which drafts the next tokens; none loads none (default: the file mtp-<model file> next to the model)")
	f.StringVarP(&m.WeightQuant, "weight-quant", "w", "", "format of all weights: native, q8_0, q6_k, q4_1, q4_k; smaller is faster and less accurate, weights that are smaller already stay (default: as stored, experts as far as the memory allows)")
	f.StringVarP(&m.KVQuant, "kv-quant", "k", "", "KV cache format: q8_0 (default), q4_0, q4_1, fp32")
	f.Float64Var(&m.PinnedRatio, "pinned-ratio", 0, "share of rows pinned on the device (0 to 1)")
	f.IntVar(&m.ContextLength, "context-length", 0, "context window of one sequence in tokens (0: the largest the KV budget allows)")
	f.IntVar(&m.BlockSize, "block-size", 0, "block length a block-diffusion checkpoint was trained with (32 for dLLM's BD3LM models; required for one)")
	f.IntVar(&m.BlockSteps, "block-steps", 0, "denoising passes per block of a block-diffusion checkpoint (required for one)")
}

// Command is the command of one resource for one verb: VERB KIND [KEY]
// [flags], or for a direct verb (Kind "") VERB [KEY] [flags].
//
// Parameters:
//   - Key: the name of the positional argument in the usage (ID, PATH); ""
//     for a command that takes none.
//   - KeyOptional: the key may be left out (Run gets "").
//   - Flags: registers the command's own flags on variables of the closure
//     that built the command, so every run gets fresh ones.
//   - Run: does the work and returns the result Print prints; nil prints
//     Done.
type Command struct {
	Verb        Verb
	Kind        string
	Key         string
	KeyOptional bool
	Short       string
	Long        string
	Example     string
	Flags       func(f *pflag.FlagSet)
	Run         func(ctx context.Context, c *CLI, key string) (any, error)
}

// Rower is a result that prints as a table: aligned columns under a header.
type Rower interface {
	Columns() []string
	Rows() [][]string
}

// Keyer is a result that has keys: -o id prints them, one per line.
type Keyer interface {
	Keys() []string
}

// Done is the result of a command that returns no object of its own: what
// was done to which key.
type Done struct {
	Verb Verb   `json:"verb"`
	Kind string `json:"kind,omitempty"`
	Key  string `json:"key,omitempty"`
}

// String is the done line: "deleted principal team".
func (d Done) String() string {
	return strings.Join(slices.DeleteFunc([]string{d.Verb.Past(), d.Kind, d.Key}, func(s string) bool { return s == "" }), " ")
}

// Keys is the key of d, or none.
func (d Done) Keys() []string {
	if d.Key == "" {
		return nil
	}
	return []string{d.Key}
}

// Print prints v to c.Out in the output format of c: table (a Rower as
// aligned columns, a fmt.Stringer as its text, anything else as JSON), json
// (v as indented JSON) or id (the keys of a Keyer, one per line).
func Print(c *CLI, v any) error {
	switch c.Output {
	case OUTPUT_JSON:
		return printJSON(c.Out, v)
	case OUTPUT_ID:
		k, ok := v.(Keyer)
		if !ok {
			return fmt.Errorf("%w: -o id: the result has no keys, use -o table or -o json", ErrOutput)
		}
		for _, key := range k.Keys() {
			if _, err := fmt.Fprintln(c.Out, key); err != nil {
				return err
			}
		}
		return nil
	}
	switch r := v.(type) {
	case Rower:
		return printTable(c.Out, r)
	case fmt.Stringer:
		s := r.String()
		if s != "" && !strings.HasSuffix(s, "\n") {
			s += "\n"
		}
		_, err := io.WriteString(c.Out, s)
		return err
	}
	return printJSON(c.Out, v)
}

// printJSON writes v as indented JSON.
func printJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

// printTable writes the rows of r in aligned columns under the upper case
// header; a table without rows prints nothing.
func printTable(w io.Writer, r Rower) error {
	rows := r.Rows()
	if len(rows) == 0 {
		return nil
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	line := func(cells []string) {
		// A tab or a line break in a cell would break the columns.
		clean := make([]string, len(cells))
		for i, s := range cells {
			clean[i] = strings.NewReplacer("\t", " ", "\n", " ", "\r", " ").Replace(s)
		}
		fmt.Fprintln(tw, strings.Join(clean, "\t"))
	}
	header := slices.Clone(r.Columns())
	for i := range header {
		header[i] = strings.ToUpper(header[i])
	}
	line(header)
	for _, row := range rows {
		line(row)
	}
	return tw.Flush()
}
