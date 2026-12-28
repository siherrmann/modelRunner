package filler

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// memory_atoms.go: the ONE way text enters the memory's text store (blocks, BlockIndex, postings, structure): SyncAtoms(want), the same shape as the memory head's
// headstore.Sync(want). The caller hands over the complete set of atoms that should be in a scope (content hash + text + origin); the Brain computes the difference to what it
// holds, weaves the new and changed origins, and takes back the ones that are gone (exactly: ForgetSource). Nothing else reads files or documents for the text store: there is
// no corpus loader here. The feeder is the miner's catalog (miner/cmd/kb `kb memory sync`); the Brain knows only models.SourceAtom.
//
// An origin is one document: its atoms are joined in Seq order and woven as one models.Document whose ID is the origin, so a changed origin replaces its old version
// exactly (the same replace as before) and the structure of neighbouring atoms (blocks across atom borders) stays what it was with files.

const atomStateFile = "atoms.json"

// AtomState is atoms.json: per scope and origin what the sync wove.
type AtomState struct {
	Scopes map[string]map[string]*OriginState `json:"scopes"`
}

// OriginState is the bookkeeping of one origin.
type OriginState struct {
	Fp      string   `json:"fp"`
	Version uint32   `json:"v"`
	Atoms   []string `json:"atoms"`
}

func atomStatePath(dir string) string { return filepath.Join(dir, atomStateFile) }

// ReadAtomState reads the bookkeeping of the sync in dir (an empty state when there is none).
func ReadAtomState(dir string) (*AtomState, error) {
	st := &AtomState{Scopes: map[string]map[string]*OriginState{}}
	b, err := os.ReadFile(atomStatePath(dir))
	if errors.Is(err, os.ErrNotExist) {
		return st, nil
	}
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(b, st); err != nil {
		return nil, fmt.Errorf("memory: %s: %w", atomStatePath(dir), err)
	}
	if st.Scopes == nil {
		st.Scopes = map[string]map[string]*OriginState{}
	}
	return st, nil
}

func saveAtomState(dir string, st *AtomState) error {
	b, err := json.Marshal(st)
	if err != nil {
		return err
	}
	tmp := atomStatePath(dir) + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, atomStatePath(dir))
}

func normScope(s string) string {
	if s == "" || s == "global" {
		return "global"
	}
	return store.NormPrincipal(s)
}

func fingerprint(hashes []string) string {
	h := sha256.New()
	for _, x := range hashes {
		h.Write([]byte(x))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil)[:12])
}

// originDoc is the wanted state of one origin.
type originDoc struct {
	atoms []models.SourceAtom
	hash  []string
	fp    string
}

// AtomTarget says where and as whom a sync writes.
type AtomTarget struct {
	Dir   string   // the memory directory (atoms.json lives there)
	Actor string   // the member who writes into principal scopes (writer role needed)
	Roles []string // roles of the acting principal
	// Scopes are the scopes this call is responsible for ("global" or "", or principal ids): exactly these are brought to the wanted state, so a scope that is not listed is never
	// touched (a sync of one scope does not take back another). A scope listed with no atom in want is emptied.
	Scopes []string
	// Prepare is called before documents are woven into a principal scope (the structure side of a group); optional.
	Prepare func(c *store.Context, pid string) error
}

// SyncAtoms makes the scopes of tg hold exactly the atoms of want. Idempotent: an origin whose atom hashes did not change is not touched; an origin that
// was synced before and is not in want any more is taken back. A repeated call with the same set does no work and loads nothing.
func (f *Filler) SyncAtoms(ctx context.Context, tg AtomTarget, want []models.SourceAtom) (models.AtomSyncReport, error) {
	dir := tg.Dir
	var rep models.AtomSyncReport
	st, err := ReadAtomState(dir)
	if err != nil {
		return rep, err
	}
	mine := map[string]bool{}
	for _, s := range tg.Scopes {
		mine[normScope(s)] = true
	}
	// group: scope -> origin -> atoms
	byScope := map[string]map[string]*originDoc{}
	for _, a := range want {
		if a.Hash == "" || strings.TrimSpace(a.Text) == "" {
			continue
		}
		if a.Origin == "" {
			return rep, fmt.Errorf("memory: atom %s has no origin", a.Hash)
		}
		sc := normScope(a.Scope)
		if !mine[sc] {
			return rep, fmt.Errorf("memory: atom %s is for scope %q, which this sync does not own (AtomTarget.Scopes)", a.Hash, sc)
		}
		if byScope[sc] == nil {
			byScope[sc] = map[string]*originDoc{}
		}
		o := byScope[sc][a.Origin]
		if o == nil {
			o = &originDoc{}
			byScope[sc][a.Origin] = o
		}
		o.atoms = append(o.atoms, a)
	}
	order := make([]string, 0, len(mine))
	for sc := range mine {
		order = append(order, sc)
	}
	sort.Strings(order)

	for _, sc := range order {
		have := st.Scopes[sc]
		if have == nil {
			have = map[string]*OriginState{}
		}
		wanted := byScope[sc]
		before := map[string]int{}
		for _, o := range have {
			for _, h := range o.Atoms {
				before[h]++
			}
		}
		after := map[string]int{}
		var docs []models.Document
		next := map[string]*OriginState{}
		origins := make([]string, 0, len(wanted))
		for o := range wanted {
			origins = append(origins, o)
		}
		sort.Strings(origins)
		for _, origin := range origins {
			od := wanted[origin]
			sort.SliceStable(od.atoms, func(i, j int) bool { return od.atoms[i].Seq < od.atoms[j].Seq })
			for _, a := range od.atoms {
				od.hash = append(od.hash, a.Hash)
				after[a.Hash]++
			}
			od.fp = fingerprint(od.hash)
			rep.Origins++
			old := have[origin]
			if old != nil && old.Fp == od.fp {
				rep.Unchanged++
				next[origin] = old
				continue
			}
			ver := intconv.Wrap[uint32](time.Now().Unix())
			if old != nil {
				rep.Replaced++
				ver = max(ver, old.Version+1)
			} else {
				rep.Added++
			}
			texts := make([]string, len(od.atoms))
			for i, a := range od.atoms {
				texts[i] = a.Text
			}
			title := path.Base(origin)
			if t := od.atoms[0].Meta["title"]; t != "" {
				title = t
			}
			meta := map[string]string{"title": title}
			for k, v := range od.atoms[0].Meta {
				if _, ok := meta[k]; !ok {
					meta[k] = v
				}
			}
			docs = append(docs, models.Document{ID: origin, Version: ver, Text: strings.Join(texts, "\n\n"), Meta: meta})
			next[origin] = &OriginState{Fp: od.fp, Version: ver, Atoms: od.hash}
		}
		// origins that are gone
		var gone []string
		for origin := range have {
			if wanted[origin] == nil {
				gone = append(gone, origin)
			}
		}
		sort.Strings(gone)
		for _, origin := range gone {
			if err := f.forgetOrigin(tg, sc, origin); err != nil {
				return rep, err
			}
			rep.Removed++
		}
		if len(docs) > 0 {
			var is models.IngestStats
			if sc == "global" {
				is, err = f.IngestGlobal(ctx, docs)
			} else {
				is, err = f.ingestPrincipal(tg, sc, docs)
			}
			if err != nil {
				return rep, err
			}
			rep.Ingest.Docs += is.Docs
			rep.Ingest.Blocks += is.Blocks
			rep.Ingest.NewBlocks += is.NewBlocks
			rep.Ingest.Tokens += is.Tokens
			rep.Ingest.Elapsed += is.Elapsed
		}
		for h := range after {
			if before[h] == 0 {
				rep.AtomsNew++
			}
		}
		for h := range before {
			if after[h] == 0 {
				rep.AtomsGone++
			}
		}
		if len(next) == 0 {
			delete(st.Scopes, sc)
		} else {
			st.Scopes[sc] = next
		}
		if err := saveAtomState(dir, st); err != nil { // after every scope: a crash repeats at most one scope
			return rep, err
		}
	}
	return rep, nil
}

// ingestPrincipal weaves documents into a principal scope as the actor.
func (f *Filler) ingestPrincipal(tg AtomTarget, pid string, docs []models.Document) (models.IngestStats, error) {
	c, err := f.Mgr.Context(models.Principal{User: tg.Actor, Roles: tg.Roles, Acting: []string{pid}})
	if err != nil {
		return models.IngestStats{}, err
	}
	if _, err := c.ScopeOf(pid); err != nil {
		return models.IngestStats{}, err
	}
	if tg.Prepare != nil {
		if err := tg.Prepare(c, pid); err != nil {
			return models.IngestStats{}, err
		}
	}
	return f.IngestInto(c, pid, docs)
}

// forgetOrigin takes every block of an origin out of the scope (exact deletion).
func (f *Filler) forgetOrigin(tg AtomTarget, scope, origin string) error {
	if scope == "global" {
		c, err := f.Mgr.Context(models.Principal{Roles: append([]string{models.RoleGlobalWriter}, f.Roles...)})
		if err != nil {
			return err
		}
		_, err = c.ForgetSourceIn("global", origin)
		return err
	}
	c, err := f.Mgr.Context(models.Principal{User: tg.Actor, Roles: tg.Roles, Acting: []string{scope}})
	if err != nil {
		return err
	}
	_, err = c.ForgetSourceIn(scope, origin)
	return err
}
