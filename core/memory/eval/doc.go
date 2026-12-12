// Package eval is the ONE evaluation frame of the Brain (memory V2, W7). It merges what used to be four systems: the endless-eval suites of the CLI, the
// acceptance suites (R1..R5, X), the diary generator and the ground-truth helpers (formerly memory/eval/{accept,diary,evalx}) and the control arms of the
// learning measurement.
//
// A Suite measures one thing the brain approach (infinite context, fast retrieval, learning from use) is supposed to deliver:
//
//	recall    needle / global / isolation: facts from a long stream and a global corpus, asked after the fact; per-principal isolation; latency
//	overview  R2: counting, directory and structure questions on the real repository with truth from go/ast and the file tree; growth curve + history
//	noevidence  W10: questions with no answer in the store: invented vs "I don't know" answers, the model alone vs the memory arm
//	paraphrase  W11: multi-fact summaries "in your own words": facts stated, tokens/s
//	tools     R3: tool calls in the real tool grammar: schema validity, right tool, right arguments (arms: brain off / on)
//	learn     R3/R5: the control arms Full / LearnOff / AdapterOff / Seed2 on a NEW task set, paired (gpuer/core/stats, gpuer/core/learn/gate)
//	scale     R1: open time, resident bytes per token, ingest tokens/s, disk bytes per token, crash and kill reopen (replaces internal/cmd/openbench)
//	spec      X: speculative brain draft: acceptance rate, tokens/s with and without the draft index, byte-identical to plain decoding
//	fluency   Gemma "Paris" and a LLaMA-family text smoke test
//
// Every suite has the same shape (suite.go): Name, Setup (the frozen data and its hash), Run (metrics as a table AND as JSON) and Thresholds as DATA with the
// verdicts pass / fail / inconclusive. Run (runner.go) executes `--suite NAME|all`, prints the summary and writes the JSON report. A suite that needs a model
// reports "skipped: needs model" without --model. The statistics are gpuer/core/stats and gpuer/core/learn/gate (stats.go); the seeds are explicit.
//
// The synthetic world (needle facts, fact sheets, the diary) lives here as generators with a seed and a hash; the learning loop never reads it (depguard).
// The ground-truth helpers of the old evalx/accept packages (go/ast corpus, repository questions, tool grammar) are files of this package as well.
package eval
