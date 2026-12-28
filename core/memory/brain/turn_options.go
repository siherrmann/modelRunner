package brain

import (
	"fmt"

	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// TurnOptions are the knobs of a turn of the endless runtime that the commands (`memory chat`, `memory ingest`, `memory eval`) share. They are ONE
// set so that a command opens the memory exactly the way the others do: the same flag names (cli/host.go) fill the same fields. Defaults are those of
// DefaultEndlessConfig (the retrieval pipeline on, 3 recalled excerpts, no orientation map, no speculation).
type TurnOptions struct {
	Admit        int      // candidates retrieved from the stores per turn
	NoAdmit      bool     // do not search the stores before a turn
	Recall       int      // retrieved blocks whose excerpt is put in front of the question
	Summaries    int      // idle summaries put in front of the question per scope
	Map          int      // word budget of the orientation map (largest source directories and topics) put in front of the question
	Struct       bool     // emergent structure candidates next to BM25
	NoThink      bool     // every turn starts with an empty reasoning block
	Hot          int      // cap of tokens of recent turns kept in the prompt (0 = what the context allows)
	Chunk        int      // documents are woven in chunks of at most this many tokens
	MaxNew       int      // tokens generated per turn
	Speculative  []string // decode strategy: off | brain | jacobi; empty = engine default
	Draft        int      // draft window of the speculative strategies (0 = 8)
	MemHeadStore string   // directory of the head store written by `miner index` (memhead.go); empty = off
}

// DefaultTurnOptions are the defaults of every command.
func DefaultTurnOptions() TurnOptions {
	return TurnOptions{Admit: 48, Recall: 3, Struct: true, Chunk: 1024, MaxNew: 256}
}

// Config is the EndlessConfig for the memory directory dir.
func (o TurnOptions) Config(dir string) (EndlessConfig, error) {
	if dir == "" {
		return EndlessConfig{}, fmt.Errorf("--dir DIR (the memory directory) is required")
	}
	cfg := DefaultEndlessConfig(dir)
	cfg.AdmitK, cfg.Admit, cfg.Struct, cfg.NoThink, cfg.HotTokens = o.Admit, !o.NoAdmit, o.Struct, o.NoThink, o.Hot
	cfg.RecallText, cfg.RecallSummaries, cfg.Orientation = o.Recall, o.Summaries, o.Map
	cfg.ChunkTokens = o.Chunk
	return cfg, nil
}

// Open opens the endless memory in dir on the runner with the decode strategy of o.Speculative (the draft index is enabled for "brain").
func (o TurnOptions) Open(mr *llm.ModelRunner, dir string) (*Endless, error) {
	cfg, err := o.Config(dir)
	if err != nil {
		return nil, err
	}
	e, err := OpenEndlessText(mr, cfg)
	if err != nil {
		return nil, err
	}
	e.Speculative, e.DraftTokens = o.Speculative, o.Draft
	if err := e.attachMemHead(o.MemHeadStore); err != nil { // memhead.go
		_ = e.Close()
		return nil, err
	}
	if len(o.Speculative) > 0 && e.DraftTokens < 2 {
		e.DraftTokens = 8
	}
	for _, s := range o.Speculative {
		if s == "brain" || s == "memory" {
			if err := e.EnableDrafting(); err != nil {
				_ = e.Close()
				return nil, err
			}
		}
	}
	return e, nil
}
