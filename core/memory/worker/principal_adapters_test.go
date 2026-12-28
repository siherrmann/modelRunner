package worker

import (
	"errors"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/learn/adapter"
)

// refusingSlots is a device pool that cannot load an adapter.
type refusingSlots struct{ fakeSlots }

func (refusingSlots) Load(*AdapterRegistry, string) error { return errors.New("no room") }

func TestPrincipalAdapterRegistry(t *testing.T) {
	e := newTeamEnv(t)
	reg := PrincipalAdapterRegistry(filepath.Join(e.dir, "adapters"), e.mgr)
	t.Run("the adapters live in the state directory of the principal", func(t *testing.T) {
		state, err := e.mgr.PrincipalDir(teamPID)
		require.NoError(t, err)
		d, err := reg.RoleDir(adapter.PrincipalRole(teamPID))
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(state, "adapters", "principal"), d)
	})
	t.Run("an id the store does not accept has no directory", func(t *testing.T) {
		_, err := reg.RoleDir(adapter.PrincipalRole("user:a/../b"))
		assert.ErrorContains(t, err, "no state directory")
	})
}

func TestPrincipalAdapters_Apply(t *testing.T) {
	e := newTeamEnv(t)
	reg := PrincipalAdapterRegistry(filepath.Join(e.dir, "adapters"), e.mgr)
	id := commitAdapter(t, reg, adapter.Manifest{Epoch: 1}, true)
	role := adapter.PrincipalRole(teamPID)
	t.Run("the active version of an acting principal is loaded and used", func(t *testing.T) {
		slots := &fakeSlots{loaded: map[string]string{}}
		require.NoError(t, PrincipalAdapters{Slots: slots, Reg: reg}.Apply([]string{teamPID}))
		assert.Equal(t, []string{role}, slots.loads)
		assert.Equal(t, []string{teamPID}, slots.used)
	})
	t.Run("a version that is on the device already is not loaded again", func(t *testing.T) {
		slots := &fakeSlots{loaded: map[string]string{role: id}}
		require.NoError(t, PrincipalAdapters{Slots: slots, Reg: reg}.Apply([]string{teamPID}))
		assert.Empty(t, slots.loads)
		assert.Equal(t, []string{teamPID}, slots.used)
	})
	t.Run("an outdated version is replaced", func(t *testing.T) {
		slots := &fakeSlots{loaded: map[string]string{role: "older"}}
		require.NoError(t, PrincipalAdapters{Slots: slots, Reg: reg}.Apply([]string{teamPID}))
		assert.Equal(t, []string{role}, slots.loads)
	})
	t.Run("a failed load names the role and enables nothing", func(t *testing.T) {
		slots := &refusingSlots{fakeSlots{loaded: map[string]string{}}}
		err := PrincipalAdapters{Slots: slots, Reg: reg}.Apply([]string{teamPID})
		assert.ErrorContains(t, err, role)
		assert.ErrorContains(t, err, "no room")
		assert.Nil(t, slots.used)
	})
	t.Run("without a device pool or a registry nothing is done", func(t *testing.T) {
		slots := &fakeSlots{loaded: map[string]string{}}
		assert.NoError(t, PrincipalAdapters{Reg: reg}.Apply([]string{teamPID}))
		assert.NoError(t, PrincipalAdapters{Slots: slots}.Apply([]string{teamPID}))
		assert.Nil(t, slots.used)
	})
}
