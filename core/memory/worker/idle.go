package worker

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/store"
)

// idle.go: work done when the model is idle (or at ingest): summaries of the communities (topics) the unit graph of the structure has,
// written back as ordinary memory units (text linked to their member blocks, retrievable like any other unit, no tags), and the
// compaction of the store runs. The summariser is the loaded model itself, reached through the Generator interface: a throw-away turn of a
// scratch user (no admission, nothing is kept in any stream).

// Generator is one throw-away generation of the loaded model (the model-bound side, implemented by the brain): the prompt is one user
// message, prefill the start of the answer; no conversation, nothing stored.
type Generator interface {
	Generate(ctx context.Context, prompt, prefill string, maxNew int) (string, error)
}

// ModelSummarizer implements store.Summarizer with the model.
type ModelSummarizer struct {
	Gen       Generator
	Ctx       context.Context
	Max       int  // new tokens per summary
	FactLines bool // also ask for the concrete facts of every group and store them in the same summary unit
}

// Summarize implements store.Summarizer.
func (s ModelSummarizer) Summarize(parts []string) (string, error) {
	var sb strings.Builder
	words := 0
	for _, p := range parts {
		w := strings.Fields(p)
		if words == 0 && len(w) > 900 { // a single long passage: its start
			w = w[:900]
			p = strings.Join(w, " ")
		}
		if words+len(w) > 900 {
			break
		}
		words += len(w)
		sb.WriteString(p)
		sb.WriteString("\n---\n")
	}
	prompt := "Summarize the following passages in at most three sentences. Keep every name, number, date and identifier exactly as written. " +
		"Output only the summary.\n\n" + sb.String()
	r, err := s.Gen.Generate(s.Ctx, prompt, "Summary:", s.Max)
	if err != nil {
		return "", err
	}
	r = cleanGenerated(r)
	if r == "" { // the model reasoned instead of summarising: keep the start of the group so the unit still carries its words
		r = strings.Join(strings.Fields(parts[0]), " ")
		if len(r) > 300 {
			r = strings.ToValidUTF8(r[:300], "") // a character may be cut at the end
		}
	}
	if s.FactLines {
		// the same group once more as fact lines: one short line per concrete fact (who, what, when, how much) -- ordinary text, no tags
		p2 := "List the concrete facts stated in the following passages as short lines, one fact per line, at most eight lines. " +
			"Keep names, numbers, dates and identifiers exactly as written. Output only the lines.\n\n" + sb.String()
		if f, ferr := s.Gen.Generate(s.Ctx, p2, "Facts:\n- ", s.Max); ferr == nil {
			if f = cleanGenerated(f); f != "" {
				r += "\nFacts:\n- " + f
			}
		}
	}
	return r, nil
}

// cleanGenerated drops a leftover reasoning block and rejects text that is the model thinking aloud instead of answering.
func cleanGenerated(r string) string {
	if i := strings.LastIndex(r, "</think>"); i >= 0 {
		r = r[i+len("</think>"):]
	}
	r = strings.TrimSpace(r)
	if strings.HasPrefix(r, "We need") || strings.HasPrefix(r, "Need ") || strings.HasPrefix(r, "<think>") {
		return ""
	}
	return r
}

// IdleWorker spends idle time on the structure memories of the active user and of the global scope.
type IdleWorker struct {
	Gen        Generator
	Override   store.Summarizer // replaces the model as the summariser (tests)
	FactLines  bool
	User       *store.Memory // memory of the active user (nil = none)
	Global     *store.Memory
	Reactivate func() // called after every summary (the summariser's turn may have deactivated the user)
}

// Summarize writes up to max new summaries of the global memory (global=true) or of the user's memory, as units of the structure memory,
// and appends them to the memory's summary file. It returns how many were written.
func (w *IdleWorker) Summarize(ctx context.Context, global bool, max, maxNew int) (int, error) {
	side := w.User
	if global {
		side = w.Global
	}
	if side == nil || !side.HasIndex() {
		return 0, fmt.Errorf("endless memory: structure index is off")
	}
	if !global && w.User == nil {
		return 0, fmt.Errorf("endless memory: no active user")
	}
	if maxNew <= 0 {
		maxNew = 400
	}
	var sum store.Summarizer = ModelSummarizer{Gen: w.Gen, Ctx: ctx, Max: maxNew, FactLines: w.FactLines}
	if w.Override != nil {
		sum = w.Override
	}
	recs, err := side.RunSummaries(sum, max, w.Reactivate)
	return len(recs), err
}

// Pending reports how many groups wait for a summary in the active user's structure and in the global one.
func (w *IdleWorker) Pending() (user, global int) {
	for i, m := range []*store.Memory{w.User, w.Global} {
		if m == nil || !m.HasIndex() {
			continue
		}
		sn := m.ReadView()
		n := sn.PendingSummaries()
		sn.Close()
		if i == 0 {
			user = n
		} else {
			global = n
		}
	}
	return
}

// Compactor merges the runs of memories whose store has more than one run or holds tombstoned blocks, and deletes the runs no snapshot pins
// any more (Maintenance.Compact / GC). A memory is looked at again only after its epoch moved.
type Compactor struct {
	seen map[*store.Memory]uint64
}

// Tick compacts the memories that need it and returns the number of runs merged.
func (c *Compactor) Tick(mems ...*store.Memory) (int, error) {
	if c.seen == nil {
		c.seen = map[*store.Memory]uint64{}
	}
	runs := 0
	for _, m := range mems {
		if m == nil || m.Scope == nil {
			continue
		}
		ep := m.Scope.Epoch()
		if e, ok := c.seen[m]; ok && e == ep {
			continue
		}
		st := m.Scope.Stats()
		if st.Runs > 1 || st.Tombstones > 0 {
			cs, err := m.Maintenance().Compact()
			if err != nil {
				return runs, err
			}
			runs += cs.Runs
		}
		m.Maintenance().GC()
		c.seen[m] = m.Scope.Epoch()
	}
	return runs, nil
}

// RunWhenIdle calls step once a second as long as nothing has happened for `after` (lastActive is the time of the last turn). It returns
// the stop function.
func RunWhenIdle(ctx context.Context, after time.Duration, lastActive func() time.Time, step func(context.Context)) (stop func()) {
	return loop(ctx, time.Second, func(ctx context.Context) {
		if time.Since(lastActive()) < after {
			return
		}
		step(ctx)
	})
}
