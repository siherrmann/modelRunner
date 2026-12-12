package model

import (
	"fmt"

	"github.com/siherrmann/validator"
)

// The validation tags of the model objects, one per action of the API. A
// field without the tag of an action is not checked for it.
//
//	cre  create: Create<Resource>
//	upd  update: Update<Resource>
//	lst  list: the filters of List<Resource>
const (
	TAG_CREATE = "cre"
	TAG_UPDATE = "upd"
	TAG_LIST   = "lst"
)

// Validate checks obj, a pointer to a model object, by its tag of the action
// tag (TAG_CREATE, ...). The error wraps ErrInvalid and names every field that
// is not valid.
func Validate(obj any, tag string) error {
	if err := validator.Validate(obj, tag); err != nil {
		return fmt.Errorf("%w: %w", ErrInvalid, err)
	}
	return nil
}
