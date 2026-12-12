package model

// Stat is the state of the endless memory: its format and the size of the
// global scope, of a user's stream and of the principals.
type Stat struct {
	Format     string          `json:"format"`
	Global     StoreStat       `json:"global"`
	User       *StoreStat      `json:"user,omitempty"`
	Principals []PrincipalStat `json:"principals,omitempty"`
	Map        string          `json:"map,omitempty"`
}

// StoreStat is the size of one store of the memory.
type StoreStat struct {
	Blocks    int64  `json:"blocks"`
	Tokens    int64  `json:"tokens"`
	Runs      int    `json:"runs"`
	DiskBytes int64  `json:"diskBytes"`
	Epoch     uint64 `json:"epoch"`
}

// PrincipalStat is the size of a principal's store.
type PrincipalStat struct {
	Principal string    `json:"principal"`
	Store     StoreStat `json:"store"`
}

// StatOptions are the options of GetStat.
//
// Parameters:
//   - MapWords: with more than 0, Stat.Map is the orientation map the memory
//     puts in front of a question, in about that many words: of the user's
//     stream, or of the global scope without a user.
//   - Model: the id of a loaded completion model whose tokenizer writes the
//     map as text ("": the topics as token ids).
type StatOptions struct {
	MapWords int    `json:"mapWords,omitempty"`
	Model    string `json:"model,omitempty"`
}

// Monitor is the state of the real-data monitors of a principal's adapter:
// the versions, the frozen sets, the outcome log and the trend of the metric
// series, as one report. Passed is the verdict of the newest measurement:
// false once the gate rejected the active version.
type Monitor struct {
	Principal string `json:"principal"`
	Report    string `json:"report"`
	Passed    bool   `json:"passed"`
}

// MonitorOptions are the options of RunMonitor.
//
// Parameters:
//   - Model: the id of a loaded completion model the stacks are measured on.
//   - Enforce: roll the active version back to its previous one when the gate
//     fails it.
type MonitorOptions struct {
	Model   string `json:"model"`
	Enforce bool   `json:"enforce,omitempty"`
}

// FreezeOptions are the options of FreezeMonitor: which frozen reference set
// to take. Sets are immutable; each freeze takes a new one.
//
// Parameters:
//   - Cloze: a new frozen cloze set from the principal's stored units; the
//     units are token ids, so it needs Model.
//   - Model: the id of a loaded completion model whose tokenizer reads the
//     units (Cloze).
//   - Tools: the tool task set from the verified tool outcomes of the log.
//   - Overview: the overview question set from this JSONL file, one
//     {"task": ..., "accept": [...]} per line.
type FreezeOptions struct {
	Cloze    bool   `json:"cloze,omitempty"`
	Model    string `json:"model,omitempty"`
	Tools    bool   `json:"tools,omitempty"`
	Overview string `json:"overview,omitempty"`
}

// MemoryEvaluation is one run of EvaluateMemory, the one evaluation frame of
// the memory: a suite, judged against its acceptance thresholds. Evaluate
// fills Verdict and Report.
//
// Validation tags: cre (evaluate).
//
// Parameters:
//   - Mode: the suite: recall, overview, general, noevidence, paraphrase,
//     tools, learn, scale, spec or fluency.
//   - Model: the id of a loaded completion model the suites that need one run
//     on ("": they are skipped).
//   - Verdict: pass, fail, inconclusive, skipped or error.
//   - Report: the tables the suite printed and the summary.
type MemoryEvaluation struct {
	Mode    string `json:"mode" cre:"frmrecall,overview,general,noevidence,paraphrase,tools,learn,scale,spec,fluency"`
	Model   string `json:"model,omitempty"`
	Verdict string `json:"verdict,omitempty"`
	Report  string `json:"report"`
}
