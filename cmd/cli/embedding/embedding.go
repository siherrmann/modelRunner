// Package embedding is the embedding resource of the command line: create
// embedding runs an embedding model on texts, images and audio files.
package embedding

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"github.com/spf13/pflag"

	"github.com/siherrmann/modelrunner/cmd/cli"
	"github.com/siherrmann/modelrunner/model"
)

// shown is how many components of a vector the table shows.
const shown = 4

// Set is an embedding set as the command prints it: a row per item with the
// head of its vector; -o json prints the whole vectors.
type Set model.EmbeddingSet

// Columns are the columns of the table.
func (s *Set) Columns() []string { return []string{"item", "input", "dim", "vector"} }

// Rows are the items in their order.
func (s *Set) Rows() [][]string {
	rows := make([][]string, len(s.Items))
	for i, it := range s.Items {
		rows[i] = []string{strconv.Itoa(i), input(it), strconv.Itoa(len(it.Vector)), head(it.Vector)}
	}
	return rows
}

// input names what an item embeds: its text and the files with it.
func input(it model.Embedding) string {
	var parts []string
	if it.Text != "" {
		parts = append(parts, it.Text)
	}
	if it.Image != "" {
		parts = append(parts, "image:"+it.Image)
	}
	if it.Audio != "" {
		parts = append(parts, "audio:"+it.Audio)
	}
	return strings.Join(parts, " ")
}

// head is the first components of v, with an ellipsis when there are more.
func head(v []float32) string {
	parts := make([]string, 0, shown+1)
	for _, x := range v[:min(shown, len(v))] {
		parts = append(parts, strconv.FormatFloat(float64(x), 'f', 4, 32))
	}
	if len(v) > shown {
		parts = append(parts, "...")
	}
	return strings.Join(parts, " ")
}

// Resource is the commands of the embedding resource for the run c.
func Resource(c *cli.CLI) []cli.Command {
	m := model.Model{Kind: model.KIND_EMBEDDING}
	var (
		texts, images, audios []string
		stdin                 bool
		dim                   int
	)
	return []cli.Command{{
		Verb:  cli.Create,
		Kind:  "embedding",
		Short: "Embed texts, images and audio files with an embedding model",
		Long: "Loads an embedding checkpoint (BERT family, EmbeddingGemma 2) and returns one L2-normalised vector per " +
			"--text, --stdin, --image and --audio, in that order. Images and audio need an EmbeddingGemma 2 checkpoint. " +
			"--dim truncates every vector to its first components and normalises it again (Matryoshka).",
		Example: cli.Self + " create embedding --model ./all-MiniLM-L6-v2 --text \"a cat\" --text \"a dog\"\n" +
			cli.Self + " create embedding --model ./embeddinggemma-2 --image cat.png --dim 256 -o json",
		Flags: func(f *pflag.FlagSet) {
			cli.ModelFlags(f, &m)
			f.StringArrayVarP(&texts, "text", "t", nil, "a text to embed (repeatable)")
			f.BoolVar(&stdin, "stdin", false, "embed standard input as one more text")
			f.StringArrayVar(&images, "image", nil, "an image file to embed (repeatable)")
			f.StringArrayVar(&audios, "audio", nil, "a WAV or MP3 file to embed (repeatable)")
			f.IntVar(&dim, "dim", 0, "truncate the vectors to this width (0: the width of the checkpoint)")
		},
		Run: func(ctx context.Context, c *cli.CLI, _ string) (any, error) {
			set := model.EmbeddingSet{Dim: dim}
			for _, t := range texts {
				set.Items = append(set.Items, model.Embedding{Text: t})
			}
			if stdin {
				t, err := c.Text("", true)
				if err != nil {
					return nil, err
				}
				set.Items = append(set.Items, model.Embedding{Text: t})
			}
			for _, p := range images {
				set.Items = append(set.Items, model.Embedding{Image: p})
			}
			for _, p := range audios {
				set.Items = append(set.Items, model.Embedding{Audio: p})
			}
			if len(set.Items) == 0 {
				return nil, fmt.Errorf("%w: give at least one --text, --stdin, --image or --audio", model.ErrInvalid)
			}
			api, id, err := c.Load(ctx, &m)
			if err != nil {
				return nil, err
			}
			set.Model = id
			out, err := api.CreateEmbedding(ctx, &set)
			if err != nil {
				return nil, err
			}
			return (*Set)(out), nil
		},
	}}
}
