package llm

import (
	"bytes"
	"errors"
	"io"
	"os"
	"testing"

	"github.com/siherrmann/gpuer/backend"

	"github.com/stretchr/testify/require"
)

// captureStderr returns what fn writes to standard error, where the package's load warnings go.
func captureStderr(t *testing.T, fn func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	require.NoError(t, err)
	orig := os.Stderr
	os.Stderr = w
	defer func() { os.Stderr = orig }()

	fn()

	require.NoError(t, w.Close())
	os.Stderr = orig
	var buf bytes.Buffer
	_, err = io.Copy(&buf, r)
	require.NoError(t, err)
	return buf.String()
}

// failingCopyDriver fails every device-to-host copy.
type failingCopyDriver struct{ backend.GPUDriver }

func (failingCopyDriver) MemcpyD2H(dst []byte, src backend.DevicePtr) error {
	return errors.New("readback failed")
}
