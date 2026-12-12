package llm

// cmdgrammar.go describes the command lines a constrained row may write. It is
// what a tool definition becomes on the way to the decoder: for every command its
// words, its positional arguments in order, its flags, and whether a fenced body
// follows. The decoder (see cmdline.go) turns that into a byte-level grammar and
// from it into the tokens that may come next, so a command line that is not
// complete, or that names a flag the command does not have, or puts letters where
// a number goes, cannot be written at all.
//
// The description is plain data and knows nothing about where it came from. A
// value set that lives in the project (the files, the names in a code index) is
// handed over as a function or a tree to be asked, because it changes while the
// program runs.

// TreeSource is a live set of values shaped like a tree of path segments.
type TreeSource interface {
	// Children are the segments that may follow path (the already typed segments,
	// none for the root), in sorted order, and whether path is itself a member of
	// the set and not only a branch towards deeper ones. nil, false means there is
	// nothing to constrain this branch with.
	Children(path ...string) (children []string, isPath bool)
}

// SlotKind is what one argument value looks like.
type SlotKind int

const (
	// SLOT_TEXT is a word or a quoted string; nothing about it is checked but its
	// shape. It is the kind of anything without a closed set of values.
	SLOT_TEXT SlotKind = iota
	// SLOT_INT is one or more digits.
	SLOT_INT
	// SLOT_ENUM is one of Values.
	SLOT_ENUM
	// SLOT_PATH is a path through Tree, one segment at a time.
	SLOT_PATH
	// SLOT_NAME is one of the names Names returns, optionally written as
	// Type.method, or as file:Name when Qualifier lists the files.
	SLOT_NAME
)

// Slot is one argument value.
type Slot struct {
	Kind SlotKind
	// Required means the line cannot end before the value is written.
	Required bool

	// Values are the members of a SLOT_ENUM.
	Values []string

	// Tree and Sep are the value set of a SLOT_PATH. Open means only the parent of
	// the last segment has to exist: a name that is not in the tree is allowed
	// there, and from then on the rest of the value is free.
	Tree TreeSource
	Sep  string
	Open bool

	// Names lists the members of a SLOT_NAME, sorted; Qualifier is the tree of
	// files that may precede a colon. nil Names means the names are not known, and
	// the value is then free like a SLOT_TEXT.
	Names     func() []string
	Qualifier TreeSource
}

// Flag is an optional argument introduced by a dash spelling.
type Flag struct {
	// Spellings are the ways to write it, dashes included ("--regex", "-r").
	Spellings []string
	// Value is the value the flag takes, nil for a switch.
	Value *Slot
	// Repeatable allows the flag more than once.
	Repeatable bool
	// Required means the line cannot end without it.
	Required bool
}

// Body says whether a fenced block follows the command line.
type Body int

const (
	BODY_NONE Body = iota
	// BODY_OPTIONAL: a fenced block may follow; nothing makes it.
	BODY_OPTIONAL
	// BODY_REQUIRED: the line must be followed by a fence.
	BODY_REQUIRED
)

// Command is one command a row may write.
type Command struct {
	// Phrase is everything up to the first argument: the binary and the words of
	// the command ("go tool miner query search").
	Phrase string
	// Slots are the positional arguments, in order. A body is not one of them.
	Slots []Slot
	Flags []Flag
	Body  Body
}
