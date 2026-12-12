// Command t2t is modelrunner's minimal getting-started example: open a
// ModelRunner, load a language model from a local GGUF file and complete one
// prompt. CI compiles it (see .github/workflows/coverage.yml), so it cannot
// drift from the API; run it with a real model:
//
//	go run ./example/t2t path/to/model.gguf "What is the capital of France?"
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/siherrmann/modelrunner"
	"github.com/siherrmann/modelrunner/model"
)

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintf(os.Stderr, "usage: %s <model.gguf> <prompt>\n", os.Args[0])
		os.Exit(1)
	}
	modelPath, prompt := os.Args[1], os.Args[2]
	ctx := context.Background()

	mr, err := modelrunner.Open(ctx, modelrunner.Options{})
	if err != nil {
		log.Fatalf("open: %v", err)
	}
	defer mr.Close(ctx)

	m, err := mr.CreateModel(ctx, &model.Model{Kind: model.KIND_COMPLETION, Path: modelPath})
	if err != nil {
		log.Fatalf("create model: %v", err)
	}

	c, err := mr.CreateCompletion(ctx, &model.CompletionSet{
		Model:     m.ID,
		Items:     []model.Completion{{Prompt: prompt}},
		MaxTokens: 64,
	}, nil)
	if err != nil {
		log.Fatalf("create completion: %v", err)
	}
	fmt.Println(c.Items[0].Text)
}
