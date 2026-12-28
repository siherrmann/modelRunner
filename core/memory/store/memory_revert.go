package store

import (
	"bufio"
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// memory_revert.go (W2.5 e): the "derived" stage of a principal rollback -- the files the layers above the content store derived from the
// removed units. The stage is idempotent and needs no model: the structure indexes are rebuilt from the lexicon at activation, so only the
// files derived from removed units are rewritten. The order of the file operations is the one the brain used:
//
//	1. summaries / titles of the principal (a group's in its principal directory, a person's in the user state directory)
//	2. a person's stream: stream.tok, refs.bin, turns.jsonl, state.json (Manager.TruncateStream); the outcome log of the principal (OutcomeLog.Revert) and the undoing of what was learned from it
//	3. copies promoted out of the principal were retracted from global / other groups: their summaries/titles and outcome records go too
//	4. onDone(pid): the caller drops the in-memory state it derived from the principal
//
// The stages "adapters" and "logs" stay hooks of the layer above (Manager.SetRollbackStages): they need adapter registries and the monitor.

func refsOf(us []uint64, removed map[models.Ref]bool) bool {
	for _, u := range us {
		if removed[models.Ref(u)] {
			return true
		}
	}
	return false
}

// cleanRefFiles removes derived records that mention removed refs from the summary / learned-edge / title files in dir (prefix selects the
// global-* files).
func cleanRefFiles(dir, prefix string, removed map[models.Ref]bool) error {
	if _, err := filterJSONL(filepath.Join(dir, prefix+"summaries.jsonl"), func(l []byte) bool {
		var r models.SummaryRec
		return json.Unmarshal(l, &r) != nil || !refsOf(r.Members, removed)
	}); err != nil {
		return err
	}
	_, err := filterJSONL(filepath.Join(dir, prefix+"titles.jsonl"), func(l []byte) bool {
		var r titleRec
		return json.Unmarshal(l, &r) != nil || !removed[models.Ref(r.Ref)]
	})
	return err
}

// revertDerived runs the "derived" stage of the plan for a memory graph rooted at root. onDone (optional) is called with the principal id at
// the end, to let a running caller drop its caches.
func (m *Manager) revertDerived(root string, p *models.RollbackPlan, rebuild func() error, onDone func(pid string)) error {
	removed := p.RemovedSet()
	kind, name, err := SplitPrincipal(p.PID)
	if err != nil {
		return err
	}
	pdir, err := m.PrincipalDir(p.PID)
	if err != nil {
		return err
	}
	// summaries and titles of the principal (group files live in its state directory; a person's in the user directory), then its outcome log: the
	// records after the cut, of the removed contributor or based on removed blocks go; learning that was applied from them is undone (learn.go)
	var odir string
	var okind models.Kind
	if kind == models.KindGroup {
		if err := cleanRefFiles(pdir, "", removed); err != nil {
			return err
		}
		odir, okind = pdir, models.Group
	} else {
		udir := UserStateDir(root, name)
		if err := cleanRefFiles(udir, "", removed); err != nil {
			return err
		}
		if _, _, err := m.TruncateStream(p, removed); err != nil {
			return err
		}
		odir, okind = udir, models.User
	}
	opm := &Memory{Kind: okind, Dir: odir}
	if n, err := opm.OutcomeLog().Revert(p); err != nil {
		return err
	} else if n > 0 {
		if err := markLearnReset(opm); err != nil {
			return err
		}
	}
	// copies promoted out of the principal were retracted from global / other groups: their derived records go too
	if len(p.PromotedRefs) > 0 {
		pr := map[models.Ref]bool{}
		for _, r := range p.PromotedRefs {
			pr[models.Ref(r)] = true
		}
		pp := &models.RollbackPlan{Refs: p.PromotedRefs}
		if err := cleanRefFiles(root, "global-", pr); err != nil {
			return err
		}
		if n, err := (&Memory{Kind: models.Global, Dir: root}).OutcomeLog().Revert(pp); err != nil {
			return err
		} else if n > 0 {
			if err := markLearnReset(&Memory{Kind: models.Global, Dir: root}); err != nil {
				return err
			}
		}
		for _, g := range m.ListPrincipal(models.Principal{Roles: []string{models.RoleAdmin}}) {
			if g.Kind == models.KindGroup && g.ID != p.PID {
				if gd, err := m.PrincipalDir(g.ID); err == nil {
					if err := cleanRefFiles(gd, "", pr); err != nil {
						return err
					}
					if n, err := (&Memory{Kind: models.Group, Dir: gd}).OutcomeLog().Revert(pp); err != nil {
						return err
					} else if n > 0 {
						if err := markLearnReset(&Memory{Kind: models.Group, Dir: gd}); err != nil {
							return err
						}
					}
				}
			}
		}
	}
	if rebuild != nil {
		if err := rebuild(); err != nil {
			return err
		}
	}
	if onDone != nil {
		onDone(p.PID)
	}
	return nil
}

// filterJSONL rewrites a JSON-lines file keeping the lines for which keep returns true. It returns the number removed. Missing files are
// fine. The rewrite is atomic (tmp file + rename).
func filterJSONL(path string, keep func(line []byte) bool) (int, error) {
	b, err := os.ReadFile(path) // #nosec G304 -- a file of the memory directory the caller opened
	if err != nil {
		if os.IsNotExist(err) {
			return 0, nil
		}
		return 0, err
	}
	var out bytes.Buffer
	removed := 0
	sc := bufio.NewScanner(bytes.NewReader(b))
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	for sc.Scan() {
		ln := sc.Bytes()
		if len(bytes.TrimSpace(ln)) == 0 {
			continue
		}
		if keep(ln) {
			out.Write(ln)
			out.WriteByte('\n')
		} else {
			removed++
		}
	}
	if removed == 0 {
		return 0, nil
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, out.Bytes(), 0o600); err != nil {
		return 0, err
	}
	return removed, os.Rename(tmp, path)
}
