package eval

import (
	"context"
	"fmt"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/brain"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/worker"
)

// collect.go (W10): the usage phase of a principal as REAL use of the Brain, kept on disk. `memory learn collect` opens the memory of a user, ingests the
// repository as the user's own content (the units the cycle cuts next-text and cloze items from) and the global corpus (what the tool answers are based on),
// then lets the Brain answer tool tasks of the repository for real: every exchange stays in the user's stream, the call is VERIFIED against the file tree
// (the same check as the tools suite: a schema-valid call of the right tool with the right first argument) and written to the outcome log as a verified
// record; a verified answer is accepted (/good), a failed one is rejected (/bad) -- the golden log and the judgements the learning cycle reads. The tasks are
// the template tasks of the tools fixture with seeds beyond the ones of the evaluation (no task text of the evaluation sets is used: training and
// evaluation are disjoint); nothing is generated for training.

// CollectOptions are the knobs of the usage phase.
type CollectOptions struct {
	User       string // the acting user (default "dev": the user of the evaluation suites, so the adapter trained for user:dev applies to them)
	N          int    // tasks answered
	Seed0      int64  // first seed of the task pool (default Opts.Seed+200)
	SkipIngest bool
}

// CollectReport counts what was recorded.
type CollectReport struct {
	Asked, Verified, Valid int
	Docs                   int
	Tokens                 int64
}

// CollectUsage runs the usage phase on the open memory e.
func CollectUsage(ctx context.Context, env *Env, e *brain.Endless, o CollectOptions) (CollectReport, error) {
	var rep CollectReport
	if o.User == "" {
		o.User = "dev"
	}
	if o.Seed0 == 0 {
		o.Seed0 = env.Opts.Seed + 200
	}
	tf, _, err := loadToolFixture(env)
	if err != nil {
		return rep, err
	}
	if err := e.ActivateAs(o.User, nil); err != nil {
		return rep, err
	}
	if !o.SkipIngest {
		st, err := e.IngestGlobal(ctx, tf.docs)
		if err != nil {
			return rep, err
		}
		env.Printf("global corpus: %d files, %d tokens\n", st.Docs, st.Tokens)
		pst, err := e.IngestOwn(ctx, tf.docs)
		if err != nil {
			return rep, err
		}
		rep.Docs, rep.Tokens = pst.Docs, pst.Tokens
		env.Printf("own units of %s: %d files, %d tokens\n", o.User, pst.Docs, pst.Tokens)
	}
	e.Instruction = ToolSystem(tf.cmds)
	held := map[string]bool{}
	for _, t := range tf.tasks {
		held[t.Text] = true
	}
	for _, t := range tf.train { // the usage tasks of the learn suite are not used either: that suite measures on a history it makes itself
		held[t.Text] = true
	}
	var pool []ToolTask
	for seed := o.Seed0; len(pool) < o.N && seed < o.Seed0+20; seed++ {
		for _, t := range ToolTasks(tf.repo, env.Opts.ToolPerKind, seed) {
			if !held[t.Text] {
				held[t.Text] = true
				pool = append(pool, t)
			}
		}
	}
	if len(pool) > o.N {
		pool = pool[:o.N]
	}
	for i, t := range pool {
		r, err := e.Chat(ctx, o.User, "Task: "+t.Text, brain.ChatOptions{MaxTokens: 60})
		if err != nil {
			return rep, err
		}
		ans := strings.TrimSpace(answerText(r.Answer))
		call, ok, _ := ParseCall(tf.cmds, ans)
		v, _, a := t.Score(call, ok)
		rep.Asked++
		if v {
			rep.Valid++
		}
		class := models.ClassError
		verdict := worker.VerdictBad
		if a {
			class, verdict = models.ClassOK, worker.VerdictGood
			rep.Verified++
		}
		if first := strings.SplitN(ans, "\n", 2)[0]; first != "" {
			if _, err := e.NoteOutcome("Task: "+t.Text, first, class, nil); err != nil {
				return rep, err
			}
		}
		if err := e.MarkLast(verdict); err != nil {
			return rep, err
		}
		if (i+1)%25 == 0 {
			env.Printf("  %d/%d tasks: %d verified\n", i+1, len(pool), rep.Verified)
		}
	}
	if _, err := e.ApplyLearning(); err != nil {
		return rep, fmt.Errorf("apply learning: %w", err)
	}
	return rep, nil
}
