package worker

import (
	"fmt"

	"github.com/siherrmann/gpuer/core/learn/adapter"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// principal_adapters.go: per-principal adapter slots. A principal (person or group) has at most one adapter, role "principal:<id>"; the adapters of the acting principals stack (rank concatenation inside the compiled rank budget). Which adapters are on the
// device is decided PER REQUEST from the principals the request acts as, re-checked against the membership table at every turn; the slot of
// any other principal is removed from the process, so an adapter is never loaded for a request that does not act as its principal.

// PrincipalAdapterRegistry opens the adapter registry at root whose principal adapters live in the principals' state directories of the
// manager (they are deleted with the principal).
func PrincipalAdapterRegistry(root string, mgr *store.Manager) *AdapterRegistry {
	r := NewAdapterRegistry(root)
	r.PrincipalRoot = func(pid string) string {
		d, err := mgr.PrincipalDir(pid)
		if err != nil {
			return ""
		}
		return d
	}
	return r
}

// AdapterSlots is the device pool of adapters as the worker sees it (the model-bound side; implemented by the brain over llm.AdapterSlots).
type AdapterSlots interface {
	// Loaded maps the role of every slot to the id of the checkpoint it holds.
	Loaded() map[string]string
	Remove(role string)
	RemovePrincipalsExcept(keep []string)
	// Load installs the active checkpoint of the role from reg.
	Load(reg *AdapterRegistry, role string) error
	// UsePrincipals enables exactly the slots of the acting principals.
	UsePrincipals(acting []string) error
}

// PrincipalAdapters keeps the device slots in step with the principals a request acts as.
type PrincipalAdapters struct {
	Slots AdapterSlots
	Reg   *AdapterRegistry
}

// Apply makes the device hold exactly the adapters of the acting principals (most general first, the personal principal last).
func (a PrincipalAdapters) Apply(acting []string) error {
	if a.Slots == nil || a.Reg == nil {
		return nil
	}
	a.Slots.RemovePrincipalsExcept(acting)
	have := a.Slots.Loaded()
	for _, pid := range acting {
		role := adapter.PrincipalRole(pid)
		ck, _, ok := a.Reg.Active(role)
		if !ok {
			a.Slots.Remove(role)
			continue
		}
		if have[role] == ck.ID {
			continue
		}
		if err := a.Slots.Load(a.Reg, role); err != nil {
			return fmt.Errorf("adapter %s: %w", role, err)
		}
	}
	return a.Slots.UsePrincipals(acting)
}
