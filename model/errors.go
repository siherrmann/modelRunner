package model

import "errors"

// ErrInvalid is wrapped by every error of Validate: the input of a method of
// the API breaks the validation tags of its model object.
var ErrInvalid = errors.New("invalid input")

// ErrNotFound is wrapped by the errors of the API that name an object that is
// not there: a model id that is not loaded, a principal, a checkpoint.
var ErrNotFound = errors.New("not found")

// ErrExists is wrapped by the errors of a Create of the API whose object is
// there already.
var ErrExists = errors.New("exists already")

// ErrKind is wrapped by the errors of a call on a model of the wrong kind: a
// completion on an embedding model, a speech on a completion model.
var ErrKind = errors.New("wrong model kind")
