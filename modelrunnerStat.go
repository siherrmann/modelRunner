package modelrunner

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
	"github.com/siherrmann/modelrunner/model"
)

// statMapPer is how many units a topic line of the orientation map shows at
// most: the budget a turn puts in front of a question uses the same.
const statMapPer = 14

// GetStat returns the format of the memory, the size of the global scope and
// of the principals and, with a user, the size of the user's stream; the
// principals are those the user belongs to, or all of them without a user.
// With o.MapWords the orientation map is built from the stored structure,
// which needs the directory to itself: an open turn runtime is closed first
// (the next completion with a user opens it again) and a call working on the
// memory makes it ErrInvalid.
func (mr *ModelRunner) GetStat(ctx context.Context, user string, o model.StatOptions) (*model.Stat, error) {
	if o.MapWords < 0 {
		return nil, fmt.Errorf("%w: map words %d", model.ErrInvalid, o.MapWords)
	}
	m, err := mr.memory()
	if err != nil {
		return nil, err
	}
	text := tokenText
	if o.Model != "" {
		runner, _, done, err := mr.languageModel(ctx, o.Model)
		if err != nil {
			return nil, err
		}
		defer done()
		text = func(toks []int32) string {
			s, _ := runner.Tokenizer.Decode(toks)
			return s
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if o.MapWords > 0 {
		if m.calls > 0 {
			return nil, fmt.Errorf("%w: the memory is busy, its map needs it to itself", model.ErrInvalid)
		}
		if m.end != nil {
			if err := m.closeHandle(); err != nil {
				return nil, fmt.Errorf("memory: %w", err)
			}
		}
	}
	mgr, err := m.manager()
	if err != nil {
		return nil, err
	}
	out, err := m.stat(mgr, user, o.MapWords, text)
	if err != nil {
		return nil, memoryError(fmt.Errorf("get stat: %w", err))
	}
	return out, nil
}

// stat is the Stat of the memory of mgr; the caller holds mu and, with
// words, no call works on the handle.
func (m *memory) stat(mgr *store.Manager, user string, words int, text func([]int32) string) (*model.Stat, error) {
	f, err := store.ReadFormat(m.dir)
	if err != nil {
		return nil, err
	}
	out := &model.Stat{
		Format: fmt.Sprintf("%s tokenizer=%s dim=%d", f.ID, f.Tokenizer, f.Dim),
		Global: storeStat(mgr.Global().Stats()),
	}
	actor := sysAdmin
	var userScope *store.Scope
	if user != "" {
		userScope, err = mgr.PrincipalScope(store.PersonID(user))
		if err != nil {
			return nil, fmt.Errorf("user %q: %w", user, err)
		}
		st := storeStat(userScope.Stats())
		out.User, actor = &st, models.Principal{User: user}
	}
	for _, pi := range mgr.ListPrincipal(actor) {
		ps := model.PrincipalStat{Principal: pi.ID}
		if sc, err := mgr.PrincipalScope(pi.ID); err == nil {
			ps.Store = storeStat(sc.Stats())
		}
		out.Principals = append(out.Principals, ps)
	}
	if words > 0 {
		out.Map, err = orientationMap(mgr, m.dir, user, userScope, words, text)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// orientationMap is the map a turn puts in front of a question, of the
// user's stream (userScope) or of the global scope without a user. Building
// the structure index registers the ingest hooks of the store; they are put
// back afterwards, so the handle's own writers keep theirs.
func orientationMap(mgr *store.Manager, dir, user string, userScope *store.Scope, words int, text func([]int32) string) (string, error) {
	ms := store.NewMemories(mgr, dir, text)
	var pm *store.Memory
	var err error
	if user == "" {
		sc := mgr.Global()
		hook := sc.IngestHook
		defer func() { sc.IngestHook = hook }()
		err = ms.OpenGlobalIndex()
		pm = ms.Global()
	} else {
		hook := userScope.IngestHook
		defer func() { userScope.IngestHook = hook }()
		pm, err = ms.AttachPerson(user, userScope, true)
	}
	if err != nil {
		return "", fmt.Errorf("structure index: %w", err)
	}
	sn := pm.ReadView()
	defer sn.Close()
	var sb strings.Builder
	for _, e := range sn.Orientation(words, statMapPer) {
		sb.WriteString("- " + e.Text + "\n")
	}
	return sb.String(), nil
}

// storeStat is the size st of a scope as the API returns it.
func storeStat(st models.Stats) model.StoreStat {
	return model.StoreStat{Blocks: st.Blocks, Tokens: st.Tokens, Runs: st.Runs, DiskBytes: st.DiskBytes, Epoch: st.Epoch}
}

// tokenText writes tokens as their ids, "t<id>" each: the map's text without
// a tokenizer.
func tokenText(toks []int32) string {
	parts := make([]string, len(toks))
	for i, t := range toks {
		parts[i] = "t" + strconv.Itoa(int(t))
	}
	return strings.Join(parts, " ")
}
