// Package worker is the background and maintenance work on the memory store (W5.3, W6). It imports only models, store and gpuer (plus the standard
// library) and never the filler, the caller, llm, the brain or the cli; the model-bound parts are small interfaces that the brain implements
// (Generator, Trainer, Fitter, Measurer, Replayer, AdapterSlots).
//
//   - idle.go           summaries of the communities written back as ordinary units (Generator = the loaded model), IdleWorker, RunWhenIdle, and the
//     Compactor that merges runs and collects garbage through store.Maintenance.Compact / GC when nothing else happens;
//   - the learning loop (W6, learning from REAL use only; there is no synthetic source):
//     affinity.go       ApplyOutcomes: the outcome log of a principal -> co-retrieval events -> use channel and combiner weights (store/learn.go), incremental
//     from a watermark; traces.go the incremental pool of tool traces and the rejection-sampling selection; tasks.go the frozen task sets (M1 tools,
//     M6 overview); training.go the real training set (tool traces, accepted answers, retrieval-supported next text, cloze, replay, anchors);
//     cycle.go one learning cycle: train a candidate (Fitter), measure the stacks on the frozen monitors (Measurer), decide with gpuer/core/learn/gate
//     (guards non-inferior AND a task term superior), promote / reject / keep; learnworker.go the idle-time tick and Trainer; schedule.go the policy;
//   - monitor_*.go, exchanges.go   the label-free accuracy monitors of the principal adapters: frozen cloze sets, golden log, groundedness,
//     the metric store, the exchange log and the replay of the golden log. Monitors measure on REAL data only;
//   - adapters.go, principal_adapters.go   the adapter registry and the per-principal adapter slots (AdapterSlots = the device pool);
//   - rollback.go       the rollback stages above the store (derived = Maintenance.Revert, adapters, logs).
//
// There is no synthetic world in the tree (it was archived in W8): the learning loop and the monitors read real data only. Not built: Relayout (the layout gain of a multi-source trace, M0, was never measured and the Louvain layout gave nothing in W3b).
package worker
