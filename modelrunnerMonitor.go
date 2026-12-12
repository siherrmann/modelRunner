package modelrunner

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/learn/gate"
	"github.com/siherrmann/gpuer/core/stats"

	"github.com/siherrmann/modelrunner/core/memory/brain"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"github.com/siherrmann/modelrunner/model"
)

// The parameters of the monitors and of the gate of a learning cycle.
const (
	// monitorHistory is how many measurements of each kind the stored view
	// shows of the metric series.
	monitorHistory = 8
	// monitorMaxReplay is how many accepted exchanges are replayed per stack.
	monitorMaxReplay = 40
	// monitorItems is the size of a new frozen set (cloze items, tool tasks).
	monitorItems = 96
	// monitorConfidence is the confidence level of the gate intervals.
	monitorConfidence = 0.95
)

// GetMonitor returns the stored view of the monitors of principal's adapter:
// the adapter versions, the anchor, the frozen sets, the outcome log, the
// trend of the metric series and the feedback of the golden log. It loads no
// model.
func (mr *ModelRunner) GetMonitor(ctx context.Context, principal string) (*model.Monitor, error) {
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	var out *model.Monitor
	err = m.do(func(mgr *store.Manager) error {
		p, err := m.monitor(mgr, principal)
		if err != nil {
			return err
		}
		var b strings.Builder
		p.writeStored(&b)
		out = &model.Monitor{Principal: p.pid, Report: b.String(), Passed: p.passed()}
		return nil
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("get monitor of %q: %w", principal, err))
	}
	return out, nil
}

// RunMonitor measures the active adapter version of principal now on the
// checkpoint of the loaded completion model o.Model: cloze on the frozen set
// against the base model, the previous version and the anchor, golden replay
// and groundedness, and appends the result to the metric series. With
// o.Enforce a version the gate rejects is rolled back to its previous one.
func (mr *ModelRunner) RunMonitor(ctx context.Context, principal string, o model.MonitorOptions) (*model.Monitor, error) {
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	runner, path, done, err := mr.languageModel(ctx, o.Model)
	if err != nil {
		return nil, err
	}
	defer done()
	mgr, release, err := m.hold()
	if err != nil {
		return nil, err
	}
	defer release()
	p, err := m.monitor(mgr, principal)
	if err != nil {
		return nil, memoryError(fmt.Errorf("run monitor of %q: %w", principal, err))
	}
	meas, err := mr.measurer(p, path)
	if err != nil {
		return nil, fmt.Errorf("run monitor of %q: %w", principal, err)
	}
	defer meas.Close()
	var b strings.Builder
	passed, err := p.run(ctx, &b, meas, runner.Tokenizer.Decode, o.Enforce)
	if err != nil {
		return nil, memoryError(fmt.Errorf("run monitor of %q: %w", principal, err))
	}
	return &model.Monitor{Principal: p.pid, Report: b.String(), Passed: passed}, nil
}

// FreezeMonitor takes a new frozen reference set of principal's monitors:
// exactly one of o.Cloze (from the principal's stored units, read with the
// tokenizer of the loaded model o.Model), o.Tools (from the verified tool
// outcomes of the log) and o.Overview (from a JSONL file). Sets are
// immutable: a freeze always takes a new one.
func (mr *ModelRunner) FreezeMonitor(ctx context.Context, principal string, o model.FreezeOptions) (*model.Monitor, error) {
	n := 0
	for _, set := range []bool{o.Cloze, o.Tools, o.Overview != ""} {
		if set {
			n++
		}
	}
	if n != 1 {
		return nil, fmt.Errorf("%w: freeze exactly one set: cloze, tools or overview", model.ErrInvalid)
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	var decode func([]int32) (string, error)
	if o.Cloze {
		runner, _, done, err := mr.languageModel(ctx, o.Model)
		if err != nil {
			return nil, err
		}
		defer done()
		decode = runner.Tokenizer.Decode
	}
	var out *model.Monitor
	err = m.do(func(mgr *store.Manager) error {
		p, err := m.monitor(mgr, principal)
		if err != nil {
			return err
		}
		var b strings.Builder
		switch {
		case o.Cloze:
			_, err = p.freezeCloze(&b, decode)
		case o.Tools:
			err = p.freezeTools(&b)
		default:
			err = p.freezeOverview(&b, o.Overview)
		}
		if err != nil {
			return err
		}
		out = &model.Monitor{Principal: p.pid, Report: b.String(), Passed: p.passed()}
		return nil
	})
	if err != nil {
		return nil, memoryError(fmt.Errorf("freeze monitor of %q: %w", principal, err))
	}
	return out, nil
}

// principalMonitor is what the monitors and the learning cycle of one
// principal work on: its memory (the outcome log and the epoch), its monitor
// directory with the metric series and the frozen sets, and the adapter
// registry with its versions under role.
type principalMonitor struct {
	mgr  *store.Manager
	pid  string
	role string
	mdir string
	ms   *worker.MonitorStore
	reg  *worker.AdapterRegistry
	pm   *store.Memory
}

// monitor opens the monitors of the principal pid on mgr.
func (m *memory) monitor(mgr *store.Manager, pid string) (*principalMonitor, error) {
	pm, err := m.principalMemory(mgr, pid)
	if err != nil {
		return nil, err
	}
	pd, err := mgr.PrincipalDir(pm.PID)
	if err != nil {
		return nil, err
	}
	mdir := filepath.Join(pd, "monitor")
	ms, err := worker.OpenMonitorStore(mdir)
	if err != nil {
		return nil, err
	}
	return &principalMonitor{mgr: mgr, pid: pm.PID, role: adapter.PrincipalRole(pm.PID), mdir: mdir, ms: ms, reg: m.registry(mgr), pm: pm}, nil
}

// epoch is the write epoch of the principal's store.
func (p *principalMonitor) epoch() uint64 { return p.pm.Scope.WriteEpoch() }

// passed is the verdict of the newest measurement of the metric series: false
// when the gate rejected the version it measured, true before any.
func (p *principalMonitor) passed() bool {
	recs, _ := p.ms.Records()
	for i := len(recs) - 1; i >= 0; i-- {
		if recs[i].Kind == "monitor" {
			return recs[i].Note != "reject"
		}
	}
	return true
}

// measurer is the model-bound measurement of the principal's stacks on the
// checkpoint path: cloze with the trainer, answers with a runner of its own
// whose adapter branch holds the stack.
func (mr *ModelRunner) measurer(p *principalMonitor, path string) (*brain.RunnerMeasurer, error) {
	mi, err := brain.OpenModelInfo(path)
	if err != nil {
		return nil, err
	}
	return &brain.RunnerMeasurer{Info: mi, Platform: mr.o.Platform, Reg: p.reg, PID: p.pid, Work: filepath.Join(p.mdir, "work"),
		Open: func(rank int, targets []string, minLayer int) (*llm.ModelRunner, error) {
			return llm.NewModelRunner(path, mr.memoryRunnerOptions(rank, targets, minLayer))
		}}, nil
}

// frozenSet is the newest frozen cloze set, the first one taken when there
// is none (later ones only by FreezeMonitor).
func (p *principalMonitor) frozenSet(w io.Writer, decode func([]int32) (string, error)) (*worker.FrozenSet, error) {
	f, err := worker.LatestFrozen(p.mdir)
	if err != nil || f != nil {
		return f, err
	}
	return p.freezeCloze(w, decode)
}

// freezeCloze takes a new frozen cloze set from the principal's stored units,
// which decode reads.
func (p *principalMonitor) freezeCloze(w io.Writer, decode func([]int32) (string, error)) (*worker.FrozenSet, error) {
	units, err := worker.PrincipalUnits(p.mgr, p.pid, decode)
	if err != nil {
		return nil, err
	}
	f := worker.BuildFrozen(p.pid, units, p.epoch(), worker.ClozeConfig{MaxItems: monitorItems, Seed: 1})
	if len(f.Items) == 0 {
		return nil, fmt.Errorf("%w: no eligible real units yet (units of members with the training flag with enough words): nothing to freeze", model.ErrInvalid)
	}
	if err := f.Save(p.mdir); err != nil {
		return nil, err
	}
	fmt.Fprintf(w, "froze reference set %s: %d items from epoch <= %d (immutable)\n", f.ID, len(f.Items), f.Epoch)
	return f, nil
}

// freezeTools freezes the tool task set (M1) from the verified tool outcomes
// of the log.
func (p *principalMonitor) freezeTools(w io.Writer) error {
	pool := &worker.TracePool{Dir: p.mdir, Log: p.pm.OutcomeLog()}
	if _, _, err := pool.Refresh(); err != nil {
		return err
	}
	ts, err := pool.Traces()
	if err != nil {
		return err
	}
	s := worker.BuildToolTasks(p.pid, ts, p.epoch(), monitorItems, 1)
	if len(s.Items) == 0 {
		return fmt.Errorf("%w: no verified tool outcome in the log yet (record them with CreateOutcome)", model.ErrInvalid)
	}
	if err := s.Save(p.mdir); err != nil {
		return err
	}
	accept := 0
	for _, it := range s.Items {
		accept += len(it.Accept)
	}
	fmt.Fprintf(w, "froze tool task set %s: %d tasks with %d verified calls from epoch <= %d (immutable)\n", s.ID, len(s.Items), accept, s.Epoch)
	return nil
}

// freezeOverview freezes the overview question set (M6) from the JSONL file
// path: the questions and their expected strings come from the host, which
// knows the truth about its project; here they are frozen.
func (p *principalMonitor) freezeOverview(w io.Writer, path string) error {
	f, err := os.Open(path) // #nosec G304 -- the caller names the question file
	if err != nil {
		return fmt.Errorf("%w: %w", model.ErrInvalid, err)
	}
	defer f.Close()
	var items []worker.TaskItem
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		var it worker.TaskItem
		if err := json.Unmarshal(sc.Bytes(), &it); err != nil {
			return fmt.Errorf("%w: %s: %w", model.ErrInvalid, path, err)
		}
		items = append(items, it)
	}
	if err := sc.Err(); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	s := worker.NewOverviewTasks(p.pid, p.epoch(), items)
	if len(s.Items) == 0 {
		return fmt.Errorf("%w: %s holds no question with expected strings", model.ErrInvalid, path)
	}
	if err := s.Save(p.mdir); err != nil {
		return err
	}
	fmt.Fprintf(w, "froze overview question set %s: %d questions (immutable)\n", s.ID, len(s.Items))
	return nil
}

// acceptedEntries are the golden entries to replay: the explicitly accepted
// ones with excerpts or a question, newest first, at most max.
func (p *principalMonitor) acceptedEntries(max int) ([]worker.GoldenEntry, error) {
	l, err := worker.OpenGoldenLog(p.mdir)
	if err != nil {
		return nil, err
	}
	es, err := l.Accepted(false)
	if err != nil {
		return nil, err
	}
	var keep []worker.GoldenEntry
	for i := len(es) - 1; i >= 0 && len(keep) < max; i-- {
		if len(es[i].Excerpts) > 0 || es[i].Q != "" {
			keep = append(keep, es[i])
		}
	}
	return keep, nil
}

// writeStored writes the stored view of the monitors to w.
func (p *principalMonitor) writeStored(w io.Writer) {
	fmt.Fprintf(w, "principal %s  write epoch %d\n", p.pid, p.epoch())
	if man, active, err := p.reg.ListCheckpoint(p.role); err == nil {
		fmt.Fprintf(w, "adapter versions: %d, active %s\n", len(man), orNoVersion(active))
		for _, m := range man {
			mark := "  "
			if m.ID == active {
				mark = "* "
			}
			fmt.Fprintf(w, "  %s%s %-11s epoch %-5d %s %s\n", mark, m.ID, m.Status, m.Epoch, m.Created.Format("2006-01-02 15:04"), m.Reason)
		}
	}
	if a := p.ms.GetAnchor(); a != nil {
		fmt.Fprintf(w, "anchor (first approved version): %s (epoch %d)\n", a.Version, a.Epoch)
	} else {
		fmt.Fprintln(w, "anchor: none yet (the first approved version becomes the anchor)")
	}
	if f, err := worker.LatestFrozen(p.mdir); err == nil && f != nil {
		fmt.Fprintf(w, "frozen cloze set (M4): %s, %d items, epoch <= %d (hash %s)\n", f.ID, len(f.Items), f.Epoch, f.Hash[:12])
	} else {
		fmt.Fprintln(w, "frozen cloze set (M4): none (taken by the first cycle or a freeze)")
	}
	for _, k := range []worker.TaskKind{worker.TaskTools, worker.TaskOverview} {
		if s, err := worker.LatestTaskSet(p.mdir, k); err == nil && s != nil {
			fmt.Fprintf(w, "frozen %s tasks (%s): %s, %d items, epoch <= %d (hash %s)\n", k, map[worker.TaskKind]string{worker.TaskTools: "M1", worker.TaskOverview: "M6"}[k], s.ID, len(s.Items), s.Epoch, s.Hash[:12])
		} else {
			fmt.Fprintf(w, "frozen %s tasks: none\n", k)
		}
	}
	p.writeOutcomes(w)
	recs, _ := p.ms.Records()
	fmt.Fprintln(w, "metric series (newest last):")
	shown := 0
	for i := max(0, len(recs)-monitorHistory*4); i < len(recs); i++ {
		r := recs[i]
		if r.Kind == "ground" {
			continue
		}
		shown++
		fmt.Fprintf(w, "  %s %-7s v=%-14s e=%-5d %s\n", time.UnixMilli(r.T).Format("01-02 15:04"), r.Kind, orNoVersion(r.Version), r.Epoch, fmtMetrics(r.Metrics))
	}
	if shown == 0 {
		fmt.Fprintln(w, "  (none yet)")
	}
	var claims, supp float64
	nAns := 0
	for _, r := range recs {
		if r.Kind == "ground" {
			claims += r.Metrics["claims"]
			supp += r.Metrics["supported"]
			nAns++
		}
	}
	if claims > 0 {
		lo, hi := stats.Wilson(int(supp), int(claims), monitorConfidence)
		fmt.Fprintf(w, "live groundedness: %.3f of %d claims supported by the presented excerpts (CI %.3f-%.3f) over %d answers\n", supp/claims, int(claims), lo, hi, nAns)
	}
	if l, err := worker.OpenGoldenLog(p.mdir); err == nil {
		es, _ := l.All()
		fb := worker.Feedback(es, monitorConfidence)
		fmt.Fprintf(w, "golden log: %d entries: good %d, bad %d, implicit good %d / bad %d", fb.N, fb.Good, fb.Bad, fb.ImplicitGood, fb.ImplicitBad)
		if fb.Good+fb.Bad > 0 {
			fmt.Fprintf(w, "; explicit good rate %.2f (CI %.2f-%.2f)", fb.ExplicitRate, fb.ExplicitLo, fb.ExplicitHi)
		}
		if fb.N >= 6 {
			fmt.Fprintf(w, "; accepted share older half %.2f -> newer half %.2f", fb.FirstHalfRate, fb.SecondHalfRat)
		}
		fmt.Fprintln(w)
	}
	if h, _ := p.mgr.ListRollback(p.pid); len(h) > 0 {
		fmt.Fprintf(w, "rollbacks: %d (last %s: %q)\n", len(h), time.UnixMilli(h[len(h)-1].Finished).Format("2006-01-02 15:04"), h[len(h)-1].Spec.Reason)
	}
}

// writeOutcomes writes the summary of the outcome log to w.
func (p *principalMonitor) writeOutcomes(w io.Writer) {
	byKind := map[models.OutcomeKind]int{}
	byClass := map[models.OutcomeClass]int{}
	grounded, n := 0, 0
	log := p.pm.OutcomeLog()
	_, _, err := log.Scan(store.OutcomeMark{}, func(r models.Outcome) bool {
		n++
		byKind[r.Kind]++
		switch r.Kind {
		case models.OutcomeTool:
			byClass[r.Class]++
		case models.OutcomeRecall:
			if len(r.Ground) > 0 {
				grounded++
			}
		}
		return true
	})
	if err != nil || n == 0 {
		fmt.Fprintln(w, "outcome log: empty")
		return
	}
	fmt.Fprintf(w, "outcome log: %d records (generation %d): %d recall (%d with a used block), %d tool, %d judgements", n, log.Generation(),
		byKind[models.OutcomeRecall], grounded, byKind[models.OutcomeTool], byKind[models.OutcomeJudge])
	if byKind[models.OutcomeTool] > 0 {
		var cs []string
		for c, k := range byClass {
			cs = append(cs, fmt.Sprintf("%s %d", c, k))
		}
		sort.Strings(cs)
		fmt.Fprintf(w, "; tool results: %s", strings.Join(cs, ", "))
	}
	fmt.Fprintln(w)
	fmt.Fprintf(w, "  watermarks: affinity %+v, training %+v\n", log.Watermark(store.WatermarkAffinity), log.Watermark(store.WatermarkTraining))
}

// run measures the active stack now on meas (the cloze set, taken first if
// there is none, is read with decode), writes the report to w and appends a
// record to the metric series; with enforce a rejected version is rolled
// back. It returns whether the gate let the version pass.
func (p *principalMonitor) run(ctx context.Context, w io.Writer, meas worker.Measurer, decode func([]int32) (string, error), enforce bool) (bool, error) {
	st, err := p.reg.Store(p.role)
	if err != nil {
		return false, err
	}
	act, ok := st.Active()
	if !ok {
		return false, fmt.Errorf("%s has no active adapter version, nothing to monitor: %w", p.pid, model.ErrNotFound)
	}
	f, err := p.frozenSet(w, decode)
	if err != nil {
		return false, err
	}
	specs := []worker.StackRef{{Name: "current", Version: act.ID}, worker.StackBase}
	if act.Parent != "" {
		specs = append(specs, worker.StackRef{Name: "previous", Version: act.Parent})
	}
	if a := p.ms.GetAnchor(); a != nil && a.Version != act.ID && a.Version != act.Parent {
		specs = append(specs, worker.StackRef{Name: "anchor", Version: a.Version})
	}
	entries, err := p.acceptedEntries(monitorMaxReplay)
	if err != nil {
		return false, err
	}
	stacks := map[string]*gate.Stack{}
	for _, s := range specs {
		c, err := worker.ClozeScores(ctx, p.ms, meas, f, s)
		if err != nil {
			return false, fmt.Errorf("cloze of %s: %w", s.Name, err)
		}
		agree, ground, err := worker.GoldenReplay(ctx, meas, s, entries)
		if err != nil {
			return false, err
		}
		stacks[s.Name] = &gate.Stack{Name: s.Name, Cloze: c, Agree: agree, Ground: ground}
	}
	in := gate.GateInput{Cand: stacks["current"], Base: stacks["base"], Prev: stacks["previous"], Anchor: stacks["anchor"]}
	d := gate.Decide(gate.GateConfig{Conf: monitorConfidence}, in)
	writeMonitorReport(w, stacks, d, len(f.Items), len(entries))
	m := map[string]float64{"cloze": stats.Mean(in.Cand.Cloze.Loss), "cloze_base": stats.Mean(in.Base.Cloze.Loss), "exact": exactRate(in.Cand.Cloze)}
	if in.Prev != nil {
		m["cloze_prev"] = stats.Mean(in.Prev.Cloze.Loss)
	}
	if in.Anchor != nil {
		m["cloze_anchor"] = stats.Mean(in.Anchor.Cloze.Loss)
	}
	if r, n := meanGround(in.Cand.Ground); n > 0 {
		m["ground"] = r
	}
	if k, n := agreeRate(in.Cand.Agree); n > 0 {
		m["replay"] = float64(k) / float64(n)
	}
	switch d.Verdict {
	case "promote":
		m["decision"] = 1
	case "reject":
		m["decision"] = -1
	}
	if err := p.ms.Append(worker.MetricRecord{Kind: "monitor", Version: act.ID, Epoch: p.epoch(), Frozen: f.ID, Metrics: m, Note: d.Verdict}); err != nil {
		return false, err
	}
	if enforce && d.Verdict == "reject" {
		reason := "automatic rollback: monitors failed: " + strings.Join(d.Reasons, "; ")
		id, err := p.reg.RollbackCheckpoint(p.role, reason)
		if err != nil {
			return false, err
		}
		_ = p.reg.UpdateManifest(p.role, act.ID, func(m *adapter.Manifest) { m.Reason = reason; m.Gate = map[string]any{"decision": d} })
		fmt.Fprintf(w, "ENFORCED: version %s failed the monitors; active version is now %s\n", act.ID, orNoVersion(id))
		p.mgr.Audit("monitor", "auto-rollback", p.pid, fmt.Sprintf("%s -> %s: %s", act.ID, orNoVersion(id), reason))
	}
	return d.Verdict != "reject", nil
}

// writeMonitorReport writes what a monitor run measured of the stacks st and the
// gate decision d to w.
func writeMonitorReport(w io.Writer, st map[string]*gate.Stack, d gate.Decision, items, golden int) {
	fmt.Fprintf(w, "cloze on the frozen set (%d real masked units; mean nats per masked token, lower is better):\n", items)
	for _, n := range []string{"base", "previous", "anchor", "current"} {
		if s, ok := st[n]; ok {
			fmt.Fprintf(w, "  %-9s %.4f   exact reconstruction %.1f%%\n", n, stats.Mean(s.Cloze.Loss), 100*exactRate(s.Cloze))
		}
	}
	if golden > 0 {
		fmt.Fprintf(w, "golden replay (%d accepted real exchanges):\n", golden)
		for _, n := range []string{"base", "previous", "anchor", "current"} {
			if s, ok := st[n]; ok && len(s.Agree) > 0 {
				k, nn := agreeRate(s.Agree)
				lo, hi := stats.Wilson(k, nn, monitorConfidence)
				gr, gn := meanGround(s.Ground)
				fmt.Fprintf(w, "  %-9s agreement %d/%d (CI %.2f-%.2f)   groundedness %.3f over %d answers with claims\n", n, k, nn, lo, hi, gr, gn)
			}
		}
	} else {
		fmt.Fprintln(w, "golden replay: no accepted exchanges yet")
	}
	fmt.Fprintln(w, "gate checks:")
	for _, c := range d.Checks {
		fmt.Fprintf(w, "  [%-12s] %-26s n=%-4d %s\n", c.Status, c.Name, c.N, c.Detail)
	}
	fmt.Fprintf(w, "verdict: %s  (%s)\n", d.Verdict, strings.Join(d.Reasons, "; "))
}

// exactRate is the share of the cloze items reconstructed exactly.
func exactRate(c gate.ClozeScores) float64 {
	if len(c.Exact) == 0 {
		return 0
	}
	n := 0
	for _, e := range c.Exact {
		if e {
			n++
		}
	}
	return float64(n) / float64(len(c.Exact))
}

// meanGround is the mean groundedness of the answers with claims and how many
// there are.
func meanGround(gs []gate.Ground) (rate float64, n int) {
	var rs []float64
	for _, g := range gs {
		if g.N > 0 {
			rs = append(rs, g.Rate())
		}
	}
	return stats.Mean(rs), len(rs)
}

// agreeRate is how many of the replayed answers agree, of how many.
func agreeRate(a []bool) (int, int) {
	k := 0
	for _, x := range a {
		if x {
			k++
		}
	}
	return k, len(a)
}

// orNoVersion is s, or "(none)" when it is empty.
func orNoVersion(s string) string {
	if s == "" {
		return "(none)"
	}
	return s
}

// fmtMetrics writes the known metrics of m in a fixed order.
func fmtMetrics(m map[string]float64) string {
	keys := []string{"cloze_base", "cloze_prev", "cloze_anchor", "cloze", "exact", "ground", "replay", "agree", "agree_ref", "tools", "tools_ref", "valid", "valid_ref", "decision"}
	var parts []string
	for _, k := range keys {
		if v, ok := m[k]; ok {
			parts = append(parts, fmt.Sprintf("%s=%.4g", k, v))
		}
	}
	return strings.Join(parts, " ")
}
