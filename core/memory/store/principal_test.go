package store

import (
	"bytes"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// Principal tests. Fixtures here are fabricated blocks (unavoidable for isolation tests: they need known content per principal).

func admin() models.Principal { return models.Principal{Roles: []string{models.RoleAdmin}} }

func addTopic(t *testing.T, c *Context, target string, cfg *Config, r *rand.Rand, topic int, tok int32, n int) []models.Ref {
	t.Helper()
	var refs []models.Ref
	for i := 0; i < n; i++ {
		b := mkBlock(r, topic, blockTok, tok+int32(i*100))
		ref, _, err := c.AddTo(target, b, models.SourceMeta{Source: "doc", Version: 1})
		if err != nil {
			t.Fatalf("AddTo(%q): %v", target, err)
		}
		refs = append(refs, ref)
	}
	return refs
}

func refSet(rs []models.Result) map[models.Ref]bool {
	m := map[models.Ref]bool{}
	for _, r := range rs {
		m[r.Ref] = true
	}
	return m
}

func TestPrincipalMembershipPersistsAndRoles(t *testing.T) {
	cfg := testCfg()
	dir := t.TempDir()
	m, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	alice := models.Principal{User: "alice"}
	if err := m.CreatePrincipal(alice, "acme", ""); err != nil {
		t.Fatal(err)
	}
	if err := m.CreatePrincipal(alice, "acme", ""); err != models.ErrExists {
		t.Fatalf("duplicate group: %v", err)
	}
	if err := m.CreateMember(alice, "acme", "bob", models.MemberWriter, true); err != nil {
		t.Fatal(err)
	}
	if err := m.CreateMember(alice, "acme", "carol", models.MemberReader, false); err != nil {
		t.Fatal(err)
	}
	if err := m.CreateMember(models.Principal{User: "bob"}, "acme", "dave", models.MemberReader, true); err != models.ErrDenied {
		t.Fatalf("writer must not manage members: %v", err)
	}
	if err := m.SetRole(alice, "acme", "alice", models.MemberReader); err != models.ErrLastAdmin {
		t.Fatalf("last admin demotion: %v", err)
	}
	if err := m.DeleteMember(alice, "acme", "alice"); err != models.ErrLastAdmin {
		t.Fatalf("last admin removal: %v", err)
	}
	if !m.CanWrite("bob", "group:acme") || m.CanWrite("carol", "group:acme") || !m.CanRead("carol", "acme") || m.CanRead("dave", "acme") {
		t.Fatal("roles wrong")
	}
	if !m.MayTrain("bob", "acme") || m.MayTrain("carol", "acme") {
		t.Fatal("train flags wrong")
	}
	if err := m.SetTrain(alice, "acme", "carol", true); err != nil || !m.MayTrain("carol", "acme") {
		t.Fatalf("SetTrain: %v", err)
	}
	bobID := m.MemberID("bob")
	m.Close()
	m2, err := OpenManager(dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	pi, err := m2.GetPrincipal("group:acme")
	if err != nil || len(pi.Members) != 3 || pi.Kind != models.KindGroup {
		t.Fatalf("reopened principal: %+v %v", pi, err)
	}
	if m2.MemberID("bob") != bobID || m2.MemberName(bobID) != "bob" || !m2.CanWrite("bob", "acme") {
		t.Fatal("ids or roles lost across reopen")
	}
	if got := len(m2.ListPrincipal(models.Principal{User: "bob"})); got != 2 { // bob's personal + acme
		t.Fatalf("bob sees %d principals", got)
	}
	if got := len(m2.ListPrincipal(admin())); got != 4 { // alice, bob, carol personal + acme
		t.Fatalf("admin sees %d principals", got)
	}
	if log, _ := m2.ListAudit("group:acme"); len(log) < 4 {
		t.Fatalf("audit entries: %d", len(log))
	}
}

func TestGroupIsolationAndUnion(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	r := rand.New(rand.NewSource(5))
	root := admin()
	for _, g := range []string{"red", "blue"} {
		if err := m.CreatePrincipal(root, g, "owner"); err != nil {
			t.Fatal(err)
		}
	}
	_ = m.CreateMember(root, "red", "alice", models.MemberWriter, true)
	_ = m.CreateMember(root, "blue", "alice", models.MemberWriter, true)
	_ = m.CreateMember(root, "red", "bob", models.MemberReader, true)
	_ = m.CreateMember(root, "blue", "carol", models.MemberWriter, true)

	ac, err := m.Context(models.Principal{User: "alice", Acting: []string{"red", "blue"}})
	if err != nil {
		t.Fatal(err)
	}
	redRefs := addTopic(t, ac, "group:red", &cfg, r, 1, 1000, 6)
	blueRefs := addTopic(t, ac, "group:blue", &cfg, r, 1, 5000, 6)
	aliceRefs := addTopic(t, ac, "", &cfg, r, 1, 9000, 6)

	// alice (member of both) acting as both sees the union of her scopes
	rs, err := retrieveT(ac, 1, 64)
	if err != nil {
		t.Fatal(err)
	}
	got := refSet(rs)
	for _, set := range [][]models.Ref{redRefs, blueRefs, aliceRefs} {
		for _, r := range set {
			if !got[r] {
				t.Fatalf("alice misses %v", r)
			}
		}
	}
	// alice acting only as red does not see blue
	ar, err := m.Context(models.Principal{User: "alice", Acting: []string{"red"}})
	if err != nil {
		t.Fatal(err)
	}
	rs, _ = retrieveT(ar, 1, 64)
	got = refSet(rs)
	for _, r := range blueRefs {
		if got[r] {
			t.Fatal("blue block visible while acting as red")
		}
		if _, err := ar.ReadBlock(r); err != models.ErrDenied {
			t.Fatalf("ReadBlock(blue) acting as red: %v", err)
		}
	}
	// bob: member of red (reader) only; cannot act as blue, cannot write red
	if _, err := m.Context(models.Principal{User: "bob", Acting: []string{"blue"}}); err != models.ErrDenied {
		t.Fatalf("bob acting as blue: %v", err)
	}
	bc, err := m.Context(models.Principal{User: "bob", Acting: []string{"red"}})
	if err != nil {
		t.Fatal(err)
	}
	rs, _ = retrieveT(bc, 1, 64)
	got = refSet(rs)
	for _, r := range redRefs {
		if !got[r] {
			t.Fatal("bob misses red content")
		}
	}
	for _, r := range append(append([]models.Ref(nil), blueRefs...), aliceRefs...) {
		if got[r] {
			t.Fatal("bob sees foreign content")
		}
		if _, err := bc.ReadBlock(r); err != models.ErrDenied {
			t.Fatalf("bob ReadBlock: %v", err)
		}
	}
	if _, err := bc.AppendStreamTo("red", []*models.Block{mkBlock(r2(), 1, blockTok, 77)}); err != models.ErrDenied {
		t.Fatalf("reader write: %v", err)
	}
	if _, err := bc.AppendStreamTo("group:blue", nil); err != models.ErrDenied {
		t.Fatalf("non-member write: %v", err)
	}
	// a person's own store is not addressable by another user through a group id or a user id
	if _, err := m.Context(models.Principal{User: "bob", Acting: []string{"user:alice"}}); err != models.ErrDenied {
		t.Fatalf("acting as another person: %v", err)
	}
	// anonymous: global only
	an, _ := m.Context(models.Principal{})
	rs, _ = retrieveT(an, 1, 64)
	if len(rs) != 0 {
		t.Fatal("anonymous sees principal content")
	}
}

func r2() *rand.Rand { return rand.New(rand.NewSource(99)) }

func TestRemovedMemberLosesAccessImmediately(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	r := rand.New(rand.NewSource(6))
	_ = m.CreatePrincipal(admin(), "team", "boss")
	_ = m.CreateMember(admin(), "team", "bob", models.MemberWriter, true)
	bc, err := m.Context(models.Principal{User: "bob", Acting: []string{"team"}})
	if err != nil {
		t.Fatal(err)
	}
	refs := addTopic(t, bc, "team", &cfg, r, 2, 100, 5)
	rs, _ := retrieveT(bc, 2, 20)
	if len(rs) == 0 {
		t.Fatal("nothing retrieved before removal")
	}
	bobID := m.MemberID("bob")
	if err := m.DeleteMember(models.Principal{User: "boss"}, "team", "bob"); err != nil {
		t.Fatal(err)
	}
	// the SAME context: reads, lexical search and writes are refused at once
	rs, _ = retrieveT(bc, 2, 20)
	for _, x := range rs {
		if x.Kind == models.Group {
			t.Fatal("removed member still retrieves group content")
		}
	}
	if _, err := bc.ReadBlock(refs[0]); err != models.ErrDenied {
		t.Fatalf("ReadBlock after removal: %v", err)
	}
	if _, _, err := bc.AddTo("team", mkBlock(r, 2, blockTok, 5), models.SourceMeta{Source: "x"}); err != models.ErrDenied {
		t.Fatalf("write after removal: %v", err)
	}
	for _, h := range bc.LexSearchAll([]int32{100, 101}, 5) {
		if h.Kind == models.Group {
			t.Fatal("lexical search leaks group")
		}
	}
	if _, err := m.Context(models.Principal{User: "bob", Acting: []string{"team"}}); err != models.ErrDenied {
		t.Fatalf("new context after removal: %v", err)
	}
	// contributions stay attributed to bob's id
	sc, _ := m.PrincipalScope("team")
	n := 0
	_ = sc.Provenance(func(p models.ProvRec) bool {
		if p.Kind == models.ProvNew && p.Member == bobID {
			n++
		}
		return true
	})
	if n != 5 || m.MemberName(bobID) != "bob" {
		t.Fatalf("attribution: %d records, name %q", n, m.MemberName(bobID))
	}
	pi, _ := m.GetPrincipal("team")
	if len(pi.Former) != 1 || pi.Former[0].User != "bob" || pi.Former[0].ID != bobID {
		t.Fatalf("former members: %+v", pi.Former)
	}
}

func TestPromotion(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	r := rand.New(rand.NewSource(7))
	_ = m.CreatePrincipal(admin(), "org", "alice")
	_ = m.CreateMember(admin(), "org", "bob", models.MemberReader, true)
	ac, _ := m.Context(models.Principal{User: "alice", Acting: []string{"org"}})
	mine := addTopic(t, ac, "", &cfg, r, 3, 100, 3)
	if _, err := ac.Promote(mine, "org", nil); err != models.ErrDenied {
		t.Fatalf("promote without approve: %v", err)
	}
	if n, err := ac.Promote(mine, "org", func(models.PromotionRequest) bool { return false }); err != models.ErrNotAppro || n != 0 {
		t.Fatalf("refused promotion: %d %v", n, err)
	}
	var seen models.PromotionRequest
	n, err := ac.Promote(mine, "org", func(p models.PromotionRequest) bool { seen = p; return true })
	if err != nil || n != 3 || seen.From != "user:alice" || seen.To != "org" || len(seen.Blocks) != 3 {
		t.Fatalf("promotion: %d %v %+v", n, err, seen)
	}
	bc, _ := m.Context(models.Principal{User: "bob", Acting: []string{"org"}})
	if _, err := bc.Promote(mine, "org", func(models.PromotionRequest) bool { return true }); err != models.ErrDenied {
		t.Fatalf("bob promoting alice's blocks: %v", err)
	}
}

func TestDeletionCascades(t *testing.T) {
	cfg := testCfg()
	m, dir := open(t, cfg)
	r := rand.New(rand.NewSource(8))
	_ = m.CreatePrincipal(admin(), "lab", "alice")
	_ = m.CreateMember(admin(), "lab", "bob", models.MemberWriter, true)
	ac, _ := m.Context(models.Principal{User: "alice", Acting: []string{"lab"}})
	mine := addTopic(t, ac, "", &cfg, r, 1, 100, 4)
	if _, err := ac.Promote(mine[:2], "global", func(models.PromotionRequest) bool { return true }); err != nil {
		t.Fatal(err)
	}
	if _, err := ac.Promote(mine[2:], "lab", func(models.PromotionRequest) bool { return true }); err != nil {
		t.Fatal(err)
	}
	gl := m.Global().Blocks()
	lab, _ := m.PrincipalScope("lab")
	if gl != 2 || lab.Blocks() != 2 {
		t.Fatalf("promoted: global %d lab %d", gl, lab.Blocks())
	}
	bc, _ := m.Context(models.Principal{User: "bob", Acting: []string{"lab"}})
	addTopic(t, bc, "lab", &cfg, r, 2, 900, 3)
	pdir, _ := m.PrincipalDir("lab")
	if err := os.WriteFile(filepath.Join(pdir, "adapter.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	// alice is the only admin of lab: deleting her is refused until the group is handed over
	if _, err := m.DeleteUser(models.Principal{User: "alice"}, "alice"); err == nil {
		t.Fatal("last admin deleted")
	}
	_ = m.CreateMember(admin(), "lab", "bob", models.MemberAdmin, true)
	n, err := m.DeleteUser(models.Principal{User: "alice"}, "alice")
	if err != nil || n != 4 {
		t.Fatalf("DeleteUser: %d %v", n, err)
	}
	if m.Global().Blocks() != 0 || lab.Blocks() != 3 { // promoted copies retracted everywhere, bob's own contributions stay
		t.Fatalf("after user delete: global %d lab %d", m.Global().Blocks(), lab.Blocks())
	}
	if _, ok := m.Role("alice", "lab"); ok {
		t.Fatal("alice still a member")
	}
	if _, err := m.GetPrincipal("user:alice"); err != models.ErrNoPrincipal {
		t.Fatalf("personal principal survives: %v", err)
	}
	if _, err := m.DeletePrincipal(models.Principal{User: "carol"}, "lab"); err != models.ErrDenied {
		t.Fatalf("non-admin DeletePrincipal: %v", err)
	}
	n, err = m.DeletePrincipal(models.Principal{User: "bob"}, "lab")
	if err != nil || n != 3 {
		t.Fatalf("DeletePrincipal: %d %v", n, err)
	}
	if _, err := m.GetPrincipal("lab"); err != models.ErrNoPrincipal {
		t.Fatal("group survives")
	}
	if _, err := os.Stat(pdir); !os.IsNotExist(err) {
		t.Fatal("state directory survives")
	}
	gdir := filepath.Join(dir, "groups")
	if ents, _ := os.ReadDir(gdir); len(ents) != 0 {
		t.Fatalf("group directory survives: %d entries", len(ents))
	}
	if _, err := bc.ReadBlock(mine[3]); err == nil {
		t.Fatal("deleted group readable")
	}
}

func TestExportGroup(t *testing.T) {
	cfg := testCfg()
	m, _ := open(t, cfg)
	r := rand.New(rand.NewSource(9))
	_ = m.CreatePrincipal(admin(), "exp", "alice")
	ac, _ := m.Context(models.Principal{User: "alice"})
	addTopic(t, ac, "exp", &cfg, r, 1, 10, 3)
	var buf bytes.Buffer
	if err := m.ExportGroup(models.Principal{User: "alice"}, "exp", &buf); err != nil || buf.Len() == 0 {
		t.Fatalf("export: %v %d", err, buf.Len())
	}
	if err := m.ExportGroup(models.Principal{User: "bob"}, "exp", &buf); err != models.ErrDenied {
		t.Fatalf("export by non-member: %v", err)
	}
}

func TestProvenanceEpochsSurviveReopen(t *testing.T) {
	cfg := testCfg()
	dir := t.TempDir()
	m, _ := OpenManager(dir, cfg)
	r := rand.New(rand.NewSource(10))
	c, _ := m.Context(models.Principal{User: "zed"})
	addTopic(t, c, "", &cfg, r, 1, 10, 5)
	sc := c.UserScope()
	e1 := sc.WriteEpoch()
	if e1 != 5 {
		t.Fatalf("write epoch %d", e1)
	}
	m.Close()
	m2, _ := OpenManager(dir, cfg)
	defer m2.Close()
	c2, _ := m2.Context(models.Principal{User: "zed"})
	if c2.UserScope().WriteEpoch() != e1 {
		t.Fatalf("epoch after reopen %d", c2.UserScope().WriteEpoch())
	}
	addTopic(t, c2, "", &cfg, r, 1, 5000, 1)
	if c2.UserScope().WriteEpoch() != e1+1 {
		t.Fatalf("epoch continues: %d", c2.UserScope().WriteEpoch())
	}
}

func TestManager_loadPrincipals(t *testing.T) {
	t.Run("an empty table is usable", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "principals.json"), []byte("{}"), 0o600))
		m := &Manager{root: dir}
		require.NoError(t, m.loadPrincipals())
		id, err := m.EnsurePerson("alice")
		require.NoError(t, err)
		assert.Equal(t, uint32(1), id)
	})
	t.Run("a table that cannot be read", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(dir, "principals.json"), 0o750))
		assert.Error(t, (&Manager{root: dir}).loadPrincipals())
	})
}

func TestManager_ListAudit(t *testing.T) {
	t.Run("no log yet", func(t *testing.T) {
		m, _ := open(t, testCfg())
		log, err := m.ListAudit("")
		require.NoError(t, err)
		assert.Empty(t, log)
	})
	t.Run("one principal or all, oldest first", func(t *testing.T) {
		m, _ := open(t, testCfg())
		m.Audit("a", "one", "group:x", "")
		m.Audit("b", "two", "group:y", "")
		m.Audit("c", "three", "group:x", "")
		log, err := m.ListAudit("group:x")
		require.NoError(t, err)
		require.Len(t, log, 2)
		assert.Equal(t, "one", log[0].Action)
		assert.Equal(t, "three", log[1].Action)
		log, err = m.ListAudit("")
		require.NoError(t, err)
		assert.Len(t, log, 3)
	})
	t.Run("a log that cannot be written or read", func(t *testing.T) {
		m, dir := open(t, testCfg())
		require.NoError(t, os.Mkdir(filepath.Join(dir, "audit.jsonl"), 0o750))
		m.Audit("a", "one", "group:x", "")
		_, err := m.ListAudit("")
		assert.Error(t, err)
	})
}

func TestManager_MemberName(t *testing.T) {
	t.Run("an unknown id has no name", func(t *testing.T) {
		m, _ := open(t, testCfg())
		id, err := m.EnsurePerson("alice")
		require.NoError(t, err)
		assert.Equal(t, "alice", m.MemberName(id))
		assert.Empty(t, m.MemberName(id+1))
	})
}

func TestManager_Role(t *testing.T) {
	t.Run("nobody has a role in an unknown group", func(t *testing.T) {
		m, _ := open(t, testCfg())
		_, ok := m.Role("alice", "group:none")
		assert.False(t, ok)
	})
}
