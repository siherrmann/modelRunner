package pytorch

import (
	"archive/zip"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// writeTestZip writes a zip archive with the given members (in order) and
// returns its path.
func writeTestZip(t *testing.T, members []zipMember) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "test.zip")
	zf, err := os.Create(p)
	require.NoError(t, err)
	zw := zip.NewWriter(zf)
	for _, m := range members {
		w, err := zw.CreateHeader(&zip.FileHeader{Name: m.name})
		require.NoError(t, err)
		_, err = w.Write(m.data)
		require.NoError(t, err)
	}
	require.NoError(t, zw.Close())
	require.NoError(t, zf.Close())
	return p
}

type zipMember struct {
	name string
	data []byte
}

func float32At(data []byte, elemOffset int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(data[elemOffset*4:]))
}

func int64At(data []byte, elemOffset int) int64 {
	return int64(binary.LittleEndian.Uint64(data[elemOffset*8:]))
}

// helper
func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := uint32(h>>10) & 0x1f
	frac := uint32(h) & 0x3ff
	var bits uint32
	switch {
	case exp == 0:
		if frac == 0 {
			bits = sign << 31
		} else {
			for frac&0x400 == 0 {
				frac <<= 1
				exp--
			}
			exp++
			frac &= 0x3ff
			bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13)
		}
	case exp == 0x1f:
		bits = (sign << 31) | (0xff << 23) | (frac << 13)
	default:
		bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13)
	}
	return math.Float32frombits(bits)
}

func float16At(data []byte, elemOffset int) float32 {
	return float16ToFloat32(binary.LittleEndian.Uint16(data[elemOffset*2:]))
}

// pickleBuilder assembles a raw pickle opcode stream byte-by-byte, mirroring
// exactly the opcodes parsePyTorchStateDict recognizes (see pickle.go's own
// doc comment) -- verified against python3 -m pickletools's disassembly of
// real torch.save output during development. Used to exercise opcode paths
// and error branches a single real torch.save fixture can't reach on its
// own (e.g. LONG_BINPUT only appears once a real state_dict's memo table
// exceeds 256 entries).
type pickleBuilder struct {
	buf []byte
}

func (b *pickleBuilder) bytes() []byte { return b.buf }

func (b *pickleBuilder) raw(bs ...byte) *pickleBuilder {
	b.buf = append(b.buf, bs...)
	return b
}

func (b *pickleBuilder) proto(version byte) *pickleBuilder { return b.raw(0x80, version) }
func (b *pickleBuilder) emptyDict() *pickleBuilder         { return b.raw('}') }
func (b *pickleBuilder) mark() *pickleBuilder              { return b.raw('(') }
func (b *pickleBuilder) emptyTuple() *pickleBuilder        { return b.raw(')') }
func (b *pickleBuilder) tuple1() *pickleBuilder            { return b.raw(0x85) }
func (b *pickleBuilder) tuple2() *pickleBuilder            { return b.raw(0x86) }
func (b *pickleBuilder) tuple3() *pickleBuilder            { return b.raw(0x87) }
func (b *pickleBuilder) tupleMark() *pickleBuilder         { return b.raw('t') }
func (b *pickleBuilder) newTrue() *pickleBuilder           { return b.raw(0x88) }
func (b *pickleBuilder) newFalse() *pickleBuilder          { return b.raw(0x89) }
func (b *pickleBuilder) none() *pickleBuilder              { return b.raw('N') }
func (b *pickleBuilder) binPersId() *pickleBuilder         { return b.raw('Q') }
func (b *pickleBuilder) reduce() *pickleBuilder            { return b.raw('R') }
func (b *pickleBuilder) setItems() *pickleBuilder          { return b.raw('u') }
func (b *pickleBuilder) setItem() *pickleBuilder           { return b.raw('s') }
func (b *pickleBuilder) build() *pickleBuilder             { return b.raw('b') }
func (b *pickleBuilder) stop() *pickleBuilder              { return b.raw('.') }
func (b *pickleBuilder) memoize() *pickleBuilder           { return b.raw(0x94) }

func (b *pickleBuilder) binUnicode(s string) *pickleBuilder {
	b.raw('X')
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(s)))
	b.buf = append(b.buf, lenBuf[:]...)
	b.buf = append(b.buf, s...)
	return b
}

func (b *pickleBuilder) shortBinUnicode(s string) *pickleBuilder {
	b.raw(0x8c, byte(len(s)))
	b.buf = append(b.buf, s...)
	return b
}

func (b *pickleBuilder) binPut(idx byte) *pickleBuilder { return b.raw('q', idx) }

func (b *pickleBuilder) longBinPut(idx uint32) *pickleBuilder {
	b.raw('r')
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], idx)
	b.buf = append(b.buf, buf[:]...)
	return b
}

func (b *pickleBuilder) binGet(idx byte) *pickleBuilder { return b.raw('h', idx) }

func (b *pickleBuilder) longBinGet(idx uint32) *pickleBuilder {
	b.raw('j')
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], idx)
	b.buf = append(b.buf, buf[:]...)
	return b
}

func (b *pickleBuilder) global(module, name string) *pickleBuilder {
	b.raw('c')
	b.buf = append(b.buf, module...)
	b.buf = append(b.buf, '\n')
	b.buf = append(b.buf, name...)
	b.buf = append(b.buf, '\n')
	return b
}

// helper
func (b *pickleBuilder) stackGlobal(module, name string) *pickleBuilder {
	b.shortBinUnicode(module)
	b.shortBinUnicode(name)
	return b.raw(0x93)
}

func (b *pickleBuilder) binInt1(v byte) *pickleBuilder { return b.raw('K', v) }

func (b *pickleBuilder) binInt2(v uint16) *pickleBuilder {
	b.raw('M')
	var buf [2]byte
	binary.LittleEndian.PutUint16(buf[:], v)
	b.buf = append(b.buf, buf[:]...)
	return b
}

func (b *pickleBuilder) binInt(v int32) *pickleBuilder {
	b.raw('J')
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], uint32(v))
	b.buf = append(b.buf, buf[:]...)
	return b
}

func (b *pickleBuilder) long1(payload ...byte) *pickleBuilder {
	b.raw(0x8a, byte(len(payload)))
	b.buf = append(b.buf, payload...)
	return b
}

// helper
func (b *pickleBuilder) tensorEntry(key string, storageKey string, dtypeModule, dtypeName string, numel int, offset byte, dim0, dim1, stride0, stride1 byte) *pickleBuilder {
	b.binUnicode(key)
	b.global("torch._utils", "_rebuild_tensor_v2")
	b.mark()
	b.mark()
	b.binUnicode("storage")
	b.global(dtypeModule, dtypeName)
	b.binUnicode(storageKey)
	b.binUnicode("cpu")
	b.binInt1(byte(numel))
	b.tupleMark()
	b.binPersId()
	b.binInt1(offset)
	b.binInt1(dim0)
	b.binInt1(dim1)
	b.tuple2()
	b.binInt1(stride0)
	b.binInt1(stride1)
	b.tuple2()
	b.newFalse()
	b.global("collections", "OrderedDict")
	b.emptyTuple()
	b.reduce()
	b.tupleMark()
	b.reduce()
	return b
}

// helper
func singleTensorStateDict(key string) []byte {
	b := &pickleBuilder{}
	b.proto(2).emptyDict().mark()
	b.tensorEntry(key, "0", "torch", "FloatStorage", 4, 0, 2, 2, 2, 1)
	b.setItems().stop()
	return b.bytes()
}
