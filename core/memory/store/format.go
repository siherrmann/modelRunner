package store

import (
	"errors"
	"io/fs"
	"path/filepath"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

// Directory format check of store/2 (memory V2, W4.3; design 3.7). Wired in W4.4: OpenManager and every scope directory check or create FORMAT before they open anything else; store/1 directories are refused.

// ErrNoFormat: the directory is missing or empty, so it can be created as a store/2 directory (EnsureFormat does that).
var ErrNoFormat = errors.New("store: directory has no content yet")

// legacyMarkers are the entries that identify a directory written by memory <= V2.W3 (format store/1: no FORMAT file).
var legacyMarkers = []string{"endless.json", "registry.json", "principals.json", "scope.json", "lex.tok", "stream.tok", "prov.log", "shards", "store"}

const formatTmp = models.FormatFile + ".tmp"

// CheckFormat reads dir/FORMAT and compares it with want. It returns nil for a store/2 directory of the same tokenizer and dimension, ErrNoFormat for
// a missing or empty directory and a *models.FormatError (errors.Is(err, models.ErrFormat)) for everything else: a V1 directory, another format,
// another tokenizer or dimension, an unreadable FORMAT. There is no converter and no read path for older formats.
func CheckFormat(fsys lsm.FS, dir string, want models.FormatInfo) error {
	if fsys == nil {
		fsys = lsm.OSFS{}
	}
	ents, err := fsys.ReadDir(dir)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return ErrNoFormat
		}
		return err
	}
	var data []byte
	marker, hasFile, other := "", false, false
	for _, e := range ents {
		switch {
		case e.Name == models.FormatFile && !e.IsDir:
			hasFile = true
		case e.Name == formatTmp:
			// the rest of an interrupted InitFormat
		default:
			other = true
			if marker == "" {
				for _, m := range legacyMarkers {
					if e.Name == m {
						marker = m
					}
				}
			}
		}
	}
	if !hasFile && !other {
		return ErrNoFormat
	}
	if hasFile {
		if data, err = lsm.ReadFile(fsys, filepath.Join(dir, models.FormatFile)); err != nil {
			return err
		}
	}
	return models.FormatCheck(dir, data, nil, marker, want)
}

// InitFormat writes dir/FORMAT (creating dir): temp file, fsync, atomic rename, directory fsync. The caller checked that the directory is empty.
func InitFormat(fsys lsm.FS, dir string, f models.FormatInfo) error {
	if fsys == nil {
		fsys = lsm.OSFS{}
	}
	b, err := f.Encode()
	if err != nil {
		return err
	}
	if err := fsys.MkdirAll(dir); err != nil {
		return err
	}
	tmp := filepath.Join(dir, formatTmp)
	if err := lsm.WriteFileSync(fsys, tmp, b); err != nil {
		return err
	}
	if err := lsm.RenameRetry(fsys, tmp, filepath.Join(dir, models.FormatFile), lsm.RetryPolicy{}); err != nil {
		return err
	}
	return fsys.SyncDir(dir)
}

// EnsureFormat checks dir and creates the FORMAT file of a fresh directory.
func EnsureFormat(fsys lsm.FS, dir string, want models.FormatInfo) error {
	err := CheckFormat(fsys, dir, want)
	if errors.Is(err, ErrNoFormat) {
		return InitFormat(fsys, dir, want)
	}
	return err
}

// ReadFormat reads the FORMAT file of a memory directory. A directory without one is reported as the *models.FormatError of its situation (a legacy
// store/1 directory: "format store/1 was written by memory <=V2.W3 ..."); a missing or empty directory is ErrNoFormat.
func ReadFormat(dir string) (models.FormatInfo, error) {
	want := models.FormatInfo{ID: models.FormatStore2, Tokenizer: "-", Dim: 1}
	b, err := lsm.ReadFile(lsm.OSFS{}, filepath.Join(dir, models.FormatFile))
	if err != nil { // no FORMAT file: a legacy directory, an empty one, or unreadable
		if cerr := CheckFormat(nil, dir, want); cerr != nil {
			return models.FormatInfo{}, cerr
		}
		return models.FormatInfo{}, err
	}
	f, perr := models.ParseFormat(b)
	if perr != nil || f.ID != models.FormatStore2 {
		return models.FormatInfo{}, models.FormatCheck(dir, b, perr, "", want)
	}
	return f, nil
}
