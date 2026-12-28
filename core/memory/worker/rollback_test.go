package worker

import (
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/gpuer/core/learn/gate"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

const teamPID = "group:team"

// commitAdapter stores a fabricated adapter version of the team with the manifest and activates it.
func commitAdapter(t *testing.T, reg *AdapterRegistry, m adapter.Manifest, activate bool) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "a.safetensors")
	require.NoError(t, adapter.Write(p, smallAdapter(rand.New(rand.NewSource(int64(m.Epoch)+9)), 4, 8)))
	ck, err := reg.Commit(adapter.PrincipalRole(teamPID), p, m, "model", "test")
	require.NoError(t, err)
	if activate {
		require.NoError(t, reg.ActivateCheckpoint(adapter.PrincipalRole(teamPID), ck.ID, "gate passed"))
	}
	return ck.ID
}

func statusOf(t *testing.T, reg *AdapterRegistry, id string) string {
	t.Helper()
	m, err := reg.Manifest(adapter.PrincipalRole(teamPID), id)
	require.NoError(t, err)
	return m.Status
}

func TestRollbackStages(t *testing.T) {
	t.Run("derived indexes, adapters and logs in this order", func(t *testing.T) {
		e := newTeamEnv(t)
		var names []string
		for _, s := range RollbackStages(e.dir, e.mgr, nil, nil) {
			names = append(names, s.Name)
			assert.NoError(t, s.Run(&models.RollbackPlan{ID: "r", PID: teamPID, HasCut: true}), "nothing derived yet: %s has nothing to do", s.Name)
		}
		assert.Equal(t, []string{"derived", "adapters", "logs"}, names)
	})
}

func TestInstallRollbackStages(t *testing.T) {
	t.Run("a contributor rollback restores adapters and cleans the logs", func(t *testing.T) {
		e := newTeamEnv(t)
		reg := PrincipalAdapterRegistry(filepath.Join(e.dir, "adapters"), e.mgr)
		var dropped []string
		InstallRollbackStages(e.dir, e.mgr, nil, func(pid string) { dropped = append(dropped, pid) })
		good := e.write(t, "alice", "team", 100)
		bad := e.write(t, "mallory", "team", 200)
		alice, mallory := e.mgr.MemberID("alice"), e.mgr.MemberID("mallory")
		v1 := commitAdapter(t, reg, adapter.Manifest{Epoch: 1, Contributors: []uint32{alice}}, true)
		v2 := commitAdapter(t, reg, adapter.Manifest{Epoch: 2, Contributors: []uint32{alice, mallory}}, true)
		dir := e.monitorDir(t, teamPID)
		gl, err := OpenGoldenLog(dir)
		require.NoError(t, err)
		for _, m := range []uint32{alice, mallory} {
			_, err = gl.Append(GoldenEntry{Member: m, Q: "q", A: "a", Verdict: VerdictGood})
			require.NoError(t, err)
		}
		clean, tainted := frozenOf(t, 1, uint64(good)), frozenOf(t, 2, uint64(good), uint64(bad))
		ms, err := OpenMonitorStore(dir)
		require.NoError(t, err)
		require.NoError(t, ms.SetAnchor(Anchor{Version: v2}))
		for _, f := range []*FrozenSet{clean, tainted} {
			require.NoError(t, f.Save(dir))
			require.NoError(t, ms.PutScores(f.ID, v1, gate.ClozeScores{Loss: []float64{1}}))
		}
		cleanTasks, taintedTasks := toolSetOf(t, 1, uint64(good)), toolSetOf(t, 2, uint64(bad))
		require.NoError(t, cleanTasks.Save(dir))
		require.NoError(t, taintedTasks.Save(dir))
		require.NoError(t, SaveLastTraining(dir, []TrainExample{{Kind: ExNextText, Answer: "x", Unit: uint64(bad)}}))

		p, err := e.mgr.CreateRollback(models.Principal{User: "boss"}, models.RollbackSpec{Principal: "team", Contributor: "mallory", Reason: "hacked"})
		require.NoError(t, err)
		assert.Equal(t, []uint64{uint64(bad)}, p.Refs)
		assert.Equal(t, []string{teamPID}, dropped, "the running Brain is told to drop its caches")

		ck, man, ok := reg.Active(adapter.PrincipalRole(teamPID))
		require.True(t, ok)
		assert.Equal(t, v1, ck.ID, "the newest version without the contributor's data is active again")
		assert.Equal(t, adapter.StatusPromoted, man.Status)
		assert.Equal(t, adapter.StatusRolledBack, statusOf(t, reg, v2))
		require.NotNil(t, ms.GetAnchor())
		assert.Equal(t, v1, ms.GetAnchor().Version)
		es, err := gl.All()
		require.NoError(t, err)
		require.Len(t, es, 1)
		assert.Equal(t, alice, es[0].Member)
		assert.Equal(t, []string{clean.ID}, FrozenIDs(dir))
		assert.Equal(t, []string{cleanTasks.ID}, TaskSetIDs(dir, TaskTools))
		_, ok = ms.GetScores(clean.ID, v1)
		assert.True(t, ok, "scores on a surviving set stay")
		_, ok = ms.GetScores(tainted.ID, v1)
		assert.False(t, ok, "scores on a removed set go with it")
		assert.Empty(t, LoadLastTraining(dir), "the replay starts fresh")
	})
}

func TestStageRunner_derived(t *testing.T) {
	t.Run("reports the principal whose caches are stale", func(t *testing.T) {
		e := newTeamEnv(t)
		e.write(t, "alice", "team", 100)
		var got string
		stages := RollbackStages(e.dir, e.mgr, nil, func(pid string) { got = pid })
		require.NoError(t, stages[0].Run(&models.RollbackPlan{ID: "r", PID: teamPID, HasCut: true}))
		assert.Equal(t, teamPID, got)
	})
}

func Test_adapterValid(t *testing.T) {
	at := time.UnixMilli(5000)
	m := adapter.Manifest{Epoch: 10, Contributors: []uint32{1, 2}, Created: at}
	for name, tc := range map[string]struct {
		plan models.RollbackPlan
		want bool
	}{
		"trained at the epoch that stays":                       {models.RollbackPlan{HasCut: true, CutSeq: 10}, true},
		"trained after the cut":                                 {models.RollbackPlan{HasCut: true, CutSeq: 9}, false},
		"trained from the contributor's data":                   {models.RollbackPlan{Member: 2}, false},
		"trained from other contributors":                       {models.RollbackPlan{Member: 3}, true},
		"trained before the contributor's data became suspect":  {models.RollbackPlan{Member: 2, SinceMs: 5001}, true},
		"trained at the time the contributor's data is suspect": {models.RollbackPlan{Member: 2, SinceMs: 5000}, false},
		"a plan that selects nothing":                           {models.RollbackPlan{}, true},
	} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, tc.want, adapterValid(m, &tc.plan)) })
	}
}

func TestStageRunner_adapters(t *testing.T) {
	setup := func(t *testing.T) (*teamEnv, *AdapterRegistry, *stageRunner) {
		e := newTeamEnv(t)
		reg := PrincipalAdapterRegistry(filepath.Join(e.dir, "adapters"), e.mgr)
		return e, reg, &stageRunner{dir: e.dir, mgr: e.mgr, reg: reg}
	}
	cut := func(epoch uint64) *models.RollbackPlan {
		return &models.RollbackPlan{ID: "r1", PID: teamPID, HasCut: true, CutSeq: epoch, Spec: models.RollbackSpec{Reason: "test"}}
	}
	role := adapter.PrincipalRole(teamPID)
	t.Run("without a registry or a version nothing happens", func(t *testing.T) {
		e, reg, b := setup(t)
		assert.NoError(t, b.adapters(cut(1)))
		assert.NoError(t, (&stageRunner{mgr: e.mgr}).adapters(cut(1)))
		_, _, ok := reg.Active(role)
		assert.False(t, ok)
	})
	t.Run("no surviving version leaves the principal without an adapter and without an anchor", func(t *testing.T) {
		e, reg, b := setup(t)
		v1 := commitAdapter(t, reg, adapter.Manifest{Epoch: 5}, true)
		v2 := commitAdapter(t, reg, adapter.Manifest{Epoch: 6}, true)
		ms, err := OpenMonitorStore(e.monitorDir(t, teamPID))
		require.NoError(t, err)
		require.NoError(t, ms.SetAnchor(Anchor{Version: v1}))
		require.NoError(t, b.adapters(cut(4)))
		_, _, ok := reg.Active(role)
		assert.False(t, ok)
		assert.Equal(t, adapter.StatusRolledBack, statusOf(t, reg, v1))
		assert.Equal(t, adapter.StatusRolledBack, statusOf(t, reg, v2))
		assert.Nil(t, ms.GetAnchor())
	})
	t.Run("an invalidated ancestor is passed over", func(t *testing.T) {
		_, reg, b := setup(t)
		v1 := commitAdapter(t, reg, adapter.Manifest{Epoch: 1}, true)
		commitAdapter(t, reg, adapter.Manifest{Epoch: 7}, true)
		commitAdapter(t, reg, adapter.Manifest{Epoch: 8}, true)
		require.NoError(t, b.adapters(cut(4)))
		ck, m, ok := reg.Active(role)
		require.True(t, ok)
		assert.Equal(t, v1, ck.ID)
		assert.Contains(t, m.Reason, "rollback r1")
	})
	t.Run("a valid active version stays and a rejected one keeps its status", func(t *testing.T) {
		_, reg, b := setup(t)
		v1 := commitAdapter(t, reg, adapter.Manifest{Epoch: 1}, true)
		v2 := commitAdapter(t, reg, adapter.Manifest{Epoch: 7}, false)
		require.NoError(t, reg.Reject(role, v2, "regression", nil))
		require.NoError(t, b.adapters(cut(4)))
		ck, _, ok := reg.Active(role)
		require.True(t, ok)
		assert.Equal(t, v1, ck.ID)
		assert.Equal(t, adapter.StatusRejected, statusOf(t, reg, v2))
	})
	t.Run("running it again changes nothing", func(t *testing.T) {
		_, reg, b := setup(t)
		v1 := commitAdapter(t, reg, adapter.Manifest{Epoch: 1}, true)
		commitAdapter(t, reg, adapter.Manifest{Epoch: 7}, true)
		require.NoError(t, b.adapters(cut(4)))
		require.NoError(t, b.adapters(cut(4)))
		ck, _, ok := reg.Active(role)
		require.True(t, ok)
		assert.Equal(t, v1, ck.ID)
		assert.Equal(t, adapter.StatusPromoted, statusOf(t, reg, v1))
	})
	t.Run("an active version with an unreadable manifest gives way to a surviving ancestor", func(t *testing.T) {
		_, reg, b := setup(t)
		v1 := commitAdapter(t, reg, adapter.Manifest{Epoch: 1}, true)
		v2 := commitAdapter(t, reg, adapter.Manifest{Epoch: 2}, true)
		p, err := reg.manifestPath(role, v2)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(p, []byte("{broken"), 0o600))
		require.NoError(t, b.adapters(cut(4)))
		ck, _, ok := reg.Active(role)
		require.True(t, ok)
		assert.Equal(t, v1, ck.ID)
	})
	t.Run("an unreadable manifest without a surviving ancestor leaves no adapter", func(t *testing.T) {
		_, reg, b := setup(t)
		v1 := commitAdapter(t, reg, adapter.Manifest{Epoch: 1}, true)
		p, err := reg.manifestPath(role, v1)
		require.NoError(t, err)
		require.NoError(t, os.Remove(p))
		require.NoError(t, b.adapters(cut(4)))
		st, err := reg.Store(role)
		require.NoError(t, err)
		_, ok := st.Active()
		assert.False(t, ok)
	})
	t.Run("a version without a manifest does not stop the stage", func(t *testing.T) {
		_, reg, b := setup(t)
		v1 := commitAdapter(t, reg, adapter.Manifest{Epoch: 1}, false)
		v2 := commitAdapter(t, reg, adapter.Manifest{Epoch: 9}, false)
		p, err := reg.manifestPath(role, v1)
		require.NoError(t, err)
		require.NoError(t, os.Remove(p))
		require.NoError(t, b.adapters(cut(4)))
		assert.Equal(t, adapter.StatusRolledBack, statusOf(t, reg, v2))
	})
}

func TestStageRunner_monitorDir(t *testing.T) {
	t.Run("the monitor directory of the principal", func(t *testing.T) {
		e := newTeamEnv(t)
		assert.Equal(t, e.monitorDir(t, teamPID), (&stageRunner{mgr: e.mgr}).monitorDir(teamPID))
	})
}

func TestStageRunner_logs(t *testing.T) {
	cut := &models.RollbackPlan{ID: "r1", PID: teamPID, HasCut: true, CutSeq: 10}
	setup := func(t *testing.T) (*stageRunner, string) {
		e := newTeamEnv(t)
		return &stageRunner{mgr: e.mgr}, e.monitorDir(t, teamPID)
	}
	t.Run("a principal without monitor data gets none", func(t *testing.T) {
		b, dir := setup(t)
		require.NoError(t, os.Remove(dir))
		require.NoError(t, b.logs(cut))
		assert.NoDirExists(t, dir)
	})
	t.Run("an epoch cut keeps what was made at or before it", func(t *testing.T) {
		b, dir := setup(t)
		gl, err := OpenGoldenLog(dir)
		require.NoError(t, err)
		ms, err := OpenMonitorStore(dir)
		require.NoError(t, err)
		for _, ep := range []uint64{10, 11} {
			_, err = gl.Append(GoldenEntry{Epoch: ep, Verdict: VerdictGood})
			require.NoError(t, err)
			require.NoError(t, ms.Append(MetricRecord{Epoch: ep, Kind: "gate"}))
			require.NoError(t, frozenOf(t, ep, ep).Save(dir))
			require.NoError(t, toolSetOf(t, ep, ep).Save(dir))
		}
		require.NoError(t, b.logs(cut))
		es, err := gl.All()
		require.NoError(t, err)
		require.Len(t, es, 1)
		assert.Equal(t, uint64(10), es[0].Epoch)
		rs, err := ms.Records()
		require.NoError(t, err)
		require.Len(t, rs, 1)
		assert.Equal(t, uint64(10), rs[0].Epoch)
		f, err := LatestFrozen(dir)
		require.NoError(t, err)
		assert.Equal(t, uint64(10), f.Epoch)
		s, err := LatestTaskSet(dir, TaskTools)
		require.NoError(t, err)
		assert.Equal(t, uint64(10), s.Epoch)
	})
	t.Run("a contributor's entries go only from the given time on", func(t *testing.T) {
		b, dir := setup(t)
		gl, err := OpenGoldenLog(dir)
		require.NoError(t, err)
		for _, en := range []GoldenEntry{{Member: 2, T: 99}, {Member: 2, T: 100}, {Member: 1, T: 200}} {
			_, err = gl.Append(en)
			require.NoError(t, err)
		}
		require.NoError(t, b.logs(&models.RollbackPlan{PID: teamPID, Member: 2, SinceMs: 100}))
		es, err := gl.All()
		require.NoError(t, err)
		require.Len(t, es, 2)
		assert.Equal(t, []int64{99, 200}, []int64{es[0].T, es[1].T})
	})
	t.Run("a damaged reference set does not stop a contributor rollback", func(t *testing.T) {
		b, dir := setup(t)
		fileAt(t, dir, "frozen", "broken.json")
		bad := frozenOf(t, 3, 77)
		require.NoError(t, bad.Save(dir))
		require.NoError(t, b.logs(&models.RollbackPlan{PID: teamPID, Member: 2, Refs: []uint64{77}}))
		assert.Equal(t, []string{"broken"}, FrozenIDs(dir))
	})
	for name, block := range map[string]string{"golden log": "golden.jsonl", "metric series": "metrics.jsonl"} {
		t.Run("an unreadable "+name+" is an error", func(t *testing.T) {
			b, dir := setup(t)
			dirAt(t, dir, block)
			assert.Error(t, b.logs(cut))
		})
	}
	for name, sub := range map[string][]string{"task set": {"tasks", "tools-x.json"}, "reference set": {"frozen", "x.json"}} {
		t.Run("a damaged "+name+" stops an epoch cut", func(t *testing.T) {
			b, dir := setup(t)
			fileAt(t, append([]string{dir}, sub...)...)
			assert.Error(t, b.logs(cut), "its epoch is unknown: the rollback must not claim success")
		})
	}
}
