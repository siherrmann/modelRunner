package store

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/siherrmann/gpuer/storage/lsm"
)

// The exclusive process lock of a store/2 directory (memory V2, W4.4; W4a-report recommendation 5). Exactly ONE process may have a memory directory
// open: the filler's WAL, the manifest edits and the garbage collection of the lsm layer assume a single owner (the start-up GC deletes everything
// the manifest does not name). The lock is the file LOCK, created with lsm.FS.CreateExcl and holding "pid=<n>". A LOCK whose pid is not a running
// process is the rest of a crash (kill -9, power loss) and is taken over; a LOCK of a live process (also of this process: one handle per directory)
// is ErrLocked.

// ErrLocked: the directory is open in this or another process.
var ErrLocked = errors.New("store: memory directory is locked by another owner")

const lockFile = "LOCK"

// dirLock is a held directory lock.
type dirLock struct {
	fsys lsm.FS
	path string
	once sync.Once
}

var heldLocks sync.Map // path -> struct{}: locks held by THIS process (a pid check alone would accept our own)

func lockDir(fsys lsm.FS, dir string) (*dirLock, error) {
	if err := fsys.MkdirAll(dir); err != nil {
		return nil, err
	}
	path := filepath.Join(dir, lockFile)
	key := strings.ToLower(filepath.Clean(path))
	if _, loaded := heldLocks.LoadOrStore(key, struct{}{}); loaded {
		return nil, fmt.Errorf("%w: %s (open in this process)", ErrLocked, dir)
	}
	for attempt := 0; attempt < 3; attempt++ {
		f, err := fsys.CreateExcl(path)
		if err == nil {
			_, werr := f.Write([]byte("pid=" + strconv.Itoa(os.Getpid()) + "\n"))
			if cerr := f.Close(); werr == nil {
				werr = cerr
			}
			if werr != nil {
				heldLocks.Delete(key)
				_ = fsys.Remove(path)
				return nil, werr
			}
			return &dirLock{fsys: fsys, path: path}, nil
		}
		if !errors.Is(err, fs.ErrExist) {
			heldLocks.Delete(key)
			return nil, err
		}
		b, rerr := lsm.ReadFile(fsys, path)
		pid := 0
		if rerr == nil {
			if s, ok := strings.CutPrefix(strings.TrimSpace(string(b)), "pid="); ok {
				pid, _ = strconv.Atoi(s)
			}
		}
		// (a LOCK that names THIS process while we do not hold it in-process is the rest of an earlier handle that died with a failed close: stale)
		if pid > 0 && pid != os.Getpid() && processAlive(pid) {
			heldLocks.Delete(key)
			return nil, fmt.Errorf("%w: %s (process %d)", ErrLocked, dir, pid)
		}
		_ = fsys.Remove(path) // stale: the owner is gone (or the file is a torn leftover); retry the exclusive create
	}
	heldLocks.Delete(key)
	return nil, fmt.Errorf("%w: %s", ErrLocked, dir)
}

func (l *dirLock) release() {
	if l == nil {
		return
	}
	l.once.Do(func() {
		_ = l.fsys.Remove(l.path)
		heldLocks.Delete(strings.ToLower(filepath.Clean(l.path)))
	})
}
