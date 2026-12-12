package modelrunner

import (
	"context"
	"fmt"
)

// DeleteConversation deletes the endless conversation of user exactly: its
// blocks, indexes, token log and the copies it promoted. What the user wrote
// into groups stays there, attributed; a contributor rollback removes it.
func (mr *ModelRunner) DeleteConversation(ctx context.Context, user string) error {
	m, err := mr.memory()
	if err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, err := m.manager(); err != nil {
		return err
	}
	if m.end != nil {
		err = m.end.DeleteConversation(user)
	} else {
		_, err = m.admin.DeleteConversation(user)
	}
	if err != nil {
		return memoryError(fmt.Errorf("delete conversation of %q: %w", user, err))
	}
	return nil
}
