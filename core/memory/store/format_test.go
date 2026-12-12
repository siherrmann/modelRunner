package store

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/siherrmann/gpuer/storage/lsm"
	"github.com/siherrmann/modelrunner/core/memory/models"
)

func TestFormatDirectories(t *testing.T) {
	want := models.FormatInfo{ID: models.FormatStore2, Tokenizer: "tokA", Dim: 64}
	mem := lsm.NewMemFS()

	// missing and empty directories are fresh
	if err := CheckFormat(mem, "fresh", want); !errors.Is(err, ErrNoFormat) {
		t.Fatalf("missing dir: %v", err)
	}
	mem.MkdirAll("empty")
	if err := CheckFormat(mem, "empty", want); !errors.Is(err, ErrNoFormat) {
		t.Fatalf("empty dir: %v", err)
	}
	// EnsureFormat creates FORMAT, a second call accepts it
	if err := EnsureFormat(mem, "fresh", want); err != nil {
		t.Fatal(err)
	}
	if err := CheckFormat(mem, "fresh", want); err != nil {
		t.Fatalf("store/2 directory rejected: %v", err)
	}
	b, _ := lsm.ReadFile(mem, "fresh/FORMAT")
	if string(b) != "gpuer-memory store/2 tokenizer=tokA dim=64\n" {
		t.Fatalf("FORMAT = %q", b)
	}
	for _, n := range mem.Tree("fresh") {
		if strings.Contains(n, ".tmp") {
			t.Fatalf("temp file left behind: %s", n)
		}
	}
	// the same directory for another tokenizer or dimension is rejected, and nothing is overwritten
	for _, other := range []models.FormatInfo{{ID: models.FormatStore2, Tokenizer: "tokB", Dim: 64}, {ID: models.FormatStore2, Tokenizer: "tokA", Dim: 32}} {
		err := EnsureFormat(mem, "fresh", other)
		var fe *models.FormatError
		if !errors.As(err, &fe) || !errors.Is(err, models.ErrFormat) {
			t.Fatalf("%+v: %v", other, err)
		}
	}
	if b2, _ := lsm.ReadFile(mem, "fresh/FORMAT"); string(b2) != string(b) {
		t.Fatal("FORMAT was overwritten")
	}

	// directories of memory <= V2.W3, whichever marker they carry
	for _, marker := range legacyMarkers {
		dir := "legacy-" + marker
		mem.MkdirAll(dir)
		if marker == "shards" || marker == "store" {
			mem.MkdirAll(dir + "/" + marker)
		} else if err := lsm.WriteFileSync(mem, dir+"/"+marker, []byte("x")); err != nil {
			t.Fatal(err)
		}
		before := strings.Join(mem.Tree(dir), ",")
		err := EnsureFormat(mem, dir, want)
		if !errors.Is(err, models.ErrFormat) || !strings.Contains(err.Error(), "store/1 was written by memory <=V2.W3") ||
			!strings.Contains(err.Error(), "create a new directory and re-ingest") || !strings.Contains(err.Error(), "found "+marker) {
			t.Fatalf("legacy dir with %s: %v", marker, err)
		}
		if names := strings.Join(mem.Tree(dir), ","); names != before {
			t.Fatalf("a rejected directory was modified: %v", names)
		}
	}
	// a non-empty directory with neither FORMAT nor a V1 marker is not silently adopted
	mem.MkdirAll("odd")
	lsm.WriteFileSync(mem, "odd/readme.txt", []byte("hi"))
	if err := EnsureFormat(mem, "odd", want); !errors.Is(err, models.ErrFormat) {
		t.Fatalf("odd dir: %v", err)
	}
	// junk FORMAT
	mem.MkdirAll("junk")
	lsm.WriteFileSync(mem, "junk/FORMAT", []byte("not a format"))
	if err := CheckFormat(mem, "junk", want); !errors.Is(err, models.ErrFormat) || !strings.Contains(err.Error(), "unreadable") {
		t.Fatalf("junk FORMAT: %v", err)
	}
}

// TestInitFormatCrash: the process dies before every operation of InitFormat: afterwards the directory is either fresh (no FORMAT, only the leftover
// temp file) or fully store/2, never a half-written FORMAT.
func TestInitFormatCrash(t *testing.T) {
	want := models.FormatInfo{ID: models.FormatStore2, Tokenizer: "tokA", Dim: 64}
	dry := lsm.NewFaultFS(lsm.NewMemFS())
	if err := InitFormat(dry, "d", want); err != nil {
		t.Fatal(err)
	}
	for n := 1; n <= dry.Ops(); n++ {
		for _, torn := range []bool{false, true} {
			mem := lsm.NewMemFS()
			ffs := lsm.NewFaultFS(mem)
			ffs.CrashAt(n, torn)
			_ = InitFormat(ffs, "d", want)
			mem.Crash()
			err := CheckFormat(mem, "d", want)
			if err != nil && !errors.Is(err, ErrNoFormat) {
				t.Fatalf("crash before op %d (torn %v): %v", n, torn, err)
			}
			if err := EnsureFormat(mem, "d", want); err != nil {
				t.Fatalf("crash before op %d (torn %v): the directory cannot be initialised again: %v", n, torn, err)
			}
		}
	}
}

func TestFormatOnDisk(t *testing.T) {
	want := models.FormatInfo{ID: models.FormatStore2, Tokenizer: "tokA", Dim: 64}
	root := t.TempDir()
	dir := filepath.Join(root, "alice")
	if err := EnsureFormat(nil, dir, want); err != nil {
		t.Fatal(err)
	}
	if err := CheckFormat(nil, dir, want); err != nil {
		t.Fatal(err)
	}
	old := filepath.Join(root, "old")
	os.MkdirAll(filepath.Join(old, "store", "blocks"), 0o755)
	os.WriteFile(filepath.Join(old, "endless.json"), []byte("{}"), 0o644)
	err := CheckFormat(nil, old, want)
	var fe *models.FormatError
	if !errors.As(err, &fe) || fe.Dir != old || !strings.Contains(fe.Error(), "this build reads store/2 only") {
		t.Fatalf("old directory: %v", err)
	}
}
