package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"unicode"
)

// Directory format of store/2 (memory V2, W4.3; design 3.7).
//
// Every memory directory carries a FORMAT file with ONE line: `gpuer-memory store/2 tokenizer=<fp> dim=<d>`. The store checks it before it opens anything else.
// A directory without FORMAT that holds the layout of memory <= V2.W3 (endless.json, registry.json, scope.json, ...), a directory of a newer format, or one
// written for another tokenizer/dimension is rejected with a *FormatError. There is NO converter, NO read path for format 1 and NO switch (design 3.7).

// FormatID names a directory format.
type FormatID string

const (
	// FormatStore1 is the layout of memory <= V2.W3 (no FORMAT file). It is only ever REPORTED, never read.
	FormatStore1 FormatID = "store/1"
	// FormatStore2 is the format of this build.
	FormatStore2 FormatID = "store/2"
)

// version is the number of a "store/<n>" format, 0 for any other id.
func (f FormatID) version() int {
	n, _ := strconv.Atoi(strings.TrimPrefix(string(f), "store/"))
	return n
}

// FormatFile is the name of the format file in a memory directory; FormatMagic its first word.
const (
	FormatFile  = "FORMAT"
	FormatMagic = "gpuer-memory"
)

// ErrFormat is matched (errors.Is) by every *FormatError.
var ErrFormat = errors.New("memory: unsupported directory format")

// FormatInfo is the content of a FORMAT file.
type FormatInfo struct {
	ID        FormatID
	Tokenizer string // tokenizer fingerprint (no white space)
	Dim       int    // centroid / embedding dimension
}

// Encode returns the FORMAT file content (one line, trailing newline).
func (f FormatInfo) Encode() ([]byte, error) {
	if f.ID == "" || badWord(string(f.ID)) {
		return nil, fmt.Errorf("models: invalid format id %q", f.ID)
	}
	if f.Tokenizer == "" || badWord(f.Tokenizer) {
		return nil, fmt.Errorf("models: invalid tokenizer fingerprint %q (non-empty, no white space)", f.Tokenizer)
	}
	if f.Dim <= 0 {
		return nil, fmt.Errorf("models: invalid dimension %d", f.Dim)
	}
	return []byte(fmt.Sprintf("%s %s tokenizer=%s dim=%d\n", FormatMagic, f.ID, f.Tokenizer, f.Dim)), nil
}

// ParseFormat parses a FORMAT file. The error is a plain error; FormatCheck turns it into a *FormatError.
func ParseFormat(b []byte) (FormatInfo, error) {
	var f FormatInfo
	line := strings.TrimSuffix(string(b), "\n")
	if strings.IndexFunc(line, func(r rune) bool { return r != ' ' && (r < 0x21 || unicode.IsSpace(r)) }) >= 0 {
		return f, errors.New("FORMAT must be one line of single-space separated words")
	}
	w := strings.Split(line, " ")
	if len(w) != 4 || w[0] != FormatMagic || w[1] == "" {
		return f, fmt.Errorf("FORMAT is not %q <id> tokenizer=<fp> dim=<d>", FormatMagic)
	}
	f.ID = FormatID(w[1])
	tok, ok := strings.CutPrefix(w[2], "tokenizer=")
	if !ok || tok == "" {
		return f, errors.New("FORMAT lacks tokenizer=")
	}
	f.Tokenizer = tok
	ds, ok := strings.CutPrefix(w[3], "dim=")
	if !ok {
		return f, errors.New("FORMAT lacks dim=")
	}
	d, err := strconv.Atoi(ds)
	if err != nil || d <= 0 {
		return f, fmt.Errorf("FORMAT has a bad dim %q", ds)
	}
	f.Dim = d
	return f, nil
}

// FormatError reports a directory this build cannot read. Error() is the user-facing message (the user is told that there is no converter).
type FormatError struct {
	Dir   string
	Found string // what was found, phrased to follow "format " (e.g. "store/1 was written by memory <=V2.W3")
	Want  string // what this build reads
	Hint  string // what to do
}

func (e *FormatError) Error() string {
	return fmt.Sprintf("memory directory %s: format %s; this build reads %s only; %s", e.Dir, e.Found, e.Want, e.Hint)
}

// Is makes errors.Is(err, ErrFormat) true.
func (e *FormatError) Is(target error) bool { return target == ErrFormat }

// reingestHint is the advice for every directory that cannot be opened.
const reingestHint = "create a new directory and re-ingest (brain.Endless.SyncAtoms)"

// LegacyFormatError is the error for a directory in the layout of memory <= V2.W3; marker names the file that identified it (e.g. "endless.json").
func LegacyFormatError(dir, marker string) *FormatError {
	return &FormatError{
		Dir:   dir,
		Found: fmt.Sprintf("%s was written by memory <=V2.W3 (found %s, no %s file)", FormatStore1, marker, FormatFile),
		Want:  string(FormatStore2),
		Hint:  reingestHint,
	}
}

// FormatCheck compares the FORMAT content of dir (data == nil: file missing, parseErr: unreadable) with what this build wants.
// legacyMarker is non-empty if a FORMAT-less directory holds the V1 layout. The result is nil if the directory is store/2 for want.
func FormatCheck(dir string, data []byte, parseErr error, legacyMarker string, want FormatInfo) error {
	if data == nil {
		if legacyMarker != "" {
			return LegacyFormatError(dir, legacyMarker)
		}
		return &FormatError{Dir: dir, Found: "unknown (no " + FormatFile + " file)", Want: string(want.ID), Hint: reingestHint}
	}
	got, err := ParseFormat(data)
	if err != nil || parseErr != nil {
		if err == nil {
			err = parseErr
		}
		return &FormatError{Dir: dir, Found: "unreadable (" + err.Error() + ")", Want: string(want.ID), Hint: reingestHint}
	}
	if got.ID != want.ID {
		hint := reingestHint
		if got.ID.version() > want.ID.version() {
			hint = "it was written by a newer build; use that build or create a new directory and re-ingest (brain.Endless.SyncAtoms)"
		}
		return &FormatError{Dir: dir, Found: string(got.ID) + " was written by another version of memory", Want: string(want.ID), Hint: hint}
	}
	if got.Tokenizer != want.Tokenizer {
		return &FormatError{Dir: dir, Found: fmt.Sprintf("%s for tokenizer %s", got.ID, got.Tokenizer), Want: fmt.Sprintf("%s for tokenizer %s", want.ID, want.Tokenizer), Hint: reingestHint}
	}
	if got.Dim != want.Dim {
		return &FormatError{Dir: dir, Found: fmt.Sprintf("%s with dim=%d", got.ID, got.Dim), Want: fmt.Sprintf("%s with dim=%d", want.ID, want.Dim), Hint: reingestHint}
	}
	return nil
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------

// ExtraVer is the version of StoreExtra.
const ExtraVer = 1

// StoreExtra is the typed content of lsm.Manifest.Extra (JSON, fixed field order). It changes atomically with the run set (one manifest generation):
// where WAL replay starts, which epoch tombstones are folded into the runs up to, which generation of the affinity graph the runs belong to, and the
// opaque filler checkpoint. Fields are only ever appended; a decoder ignores fields it does not know.
type StoreExtra struct {
	Ver            int    `json:"ver"`
	WAL            WALPos `json:"wal"`            // first WAL byte not yet contained in the runs
	TombstoneEpoch Epoch  `json:"tombstoneEpoch"` // tombstones up to this epoch are applied inside the runs
	AffinityGen    uint64 `json:"affinityGen"`    // generation of the affinity graph the runs were built with
	FillerCkpt     []byte `json:"fillerCkpt,omitempty"`
}

// MarshalJSON writes Ver as ExtraVer whatever x.Ver holds, so lsm.Manifest.SetExtra(x) and Encode give the same bytes (a zero Ver would not decode).
func (x StoreExtra) MarshalJSON() ([]byte, error) {
	type plain StoreExtra
	p := plain(x)
	p.Ver = ExtraVer
	return json.Marshal(p)
}

// Encode returns the deterministic JSON of x with Ver set to ExtraVer (usable as lsm.Manifest.Extra).
func (x StoreExtra) Encode() ([]byte, error) { return json.Marshal(x) }

// DecodeStoreExtra decodes a Manifest.Extra. An empty Extra (fresh store) is the zero value with Ver ExtraVer.
func DecodeStoreExtra(b []byte) (StoreExtra, error) {
	var x StoreExtra
	if len(b) == 0 {
		x.Ver = ExtraVer
		return x, nil
	}
	if err := json.Unmarshal(b, &x); err != nil {
		return StoreExtra{}, fmt.Errorf("models: manifest extra: %w", err)
	}
	if x.Ver < 1 {
		return StoreExtra{}, fmt.Errorf("models: manifest extra has version %d", x.Ver)
	}
	return x, nil
}

// badWord reports whether s contains white space or control characters (not allowed inside a FORMAT word).
func badWord(s string) bool {
	return strings.IndexFunc(s, func(r rune) bool { return r < 0x21 || unicode.IsSpace(r) }) >= 0
}
