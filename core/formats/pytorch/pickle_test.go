package pytorch

import (
	"bytes"
	"errors"
	"io"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func Test_parsePyTorchStateDict(t *testing.T) {
	t.Run("opcode variants", func(t *testing.T) {
		t.Run("BINPUT/BINGET memoization", func(t *testing.T) {
			tensors, err := parsePyTorchStateDict(singleTensorStateDict("w"))
			require.NoError(t, err)
			require.Contains(t, tensors, "w")
			assert.Equal(t, []int64{2, 2}, tensors["w"].Shape)
			assert.Equal(t, "Float", tensors["w"].Storage.DType)
		})

		t.Run("LONG_BINPUT/LONG_BINGET memoization", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().longBinPut(0).mark()
			b.binUnicode("w").longBinPut(1)
			b.global("torch._utils", "_rebuild_tensor_v2").longBinPut(2)
			b.mark()
			b.mark()
			b.binUnicode("storage").longBinPut(3)
			b.global("torch", "FloatStorage").longBinPut(4)
			b.binUnicode("0").longBinPut(5)
			b.binUnicode("cpu").longBinPut(6)
			b.binInt1(4)
			b.tupleMark().longBinPut(7)
			b.binPersId()
			b.binInt1(0).binInt1(2).binInt1(2).tuple2().longBinPut(8)
			b.binInt1(2).binInt1(1).tuple2().longBinPut(9)
			b.newFalse()
			b.global("collections", "OrderedDict").longBinPut(10)
			b.emptyTuple().reduce().longBinPut(11)
			b.tupleMark().longBinPut(12)
			b.reduce().longBinPut(13)
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			require.Contains(t, tensors, "w")
		})

		t.Run("STACK_GLOBAL instead of GLOBAL", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(4).emptyDict().mark()
			b.binUnicode("w")
			b.stackGlobal("torch._utils", "_rebuild_tensor_v2")
			b.mark()
			b.mark()
			b.binUnicode("storage")
			b.stackGlobal("torch", "FloatStorage")
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binInt1(4)
			b.tupleMark()
			b.binPersId()
			b.binInt1(0).binInt1(2).binInt1(2).tuple2()
			b.binInt1(2).binInt1(1).tuple2()
			b.newFalse()
			b.stackGlobal("collections", "OrderedDict")
			b.emptyTuple().reduce()
			b.tupleMark()
			b.reduce()
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			require.Contains(t, tensors, "w")
		})

		t.Run("SHORT_BINUNICODE keys", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(4).emptyDict().mark()
			b.shortBinUnicode("w")
			b.global("torch._utils", "_rebuild_tensor_v2")
			b.mark()
			b.mark()
			b.shortBinUnicode("storage")
			b.global("torch", "FloatStorage")
			b.shortBinUnicode("0")
			b.shortBinUnicode("cpu")
			b.binInt1(4)
			b.tupleMark()
			b.binPersId()
			b.binInt1(0).binInt1(2).binInt1(2).tuple2()
			b.binInt1(2).binInt1(1).tuple2()
			b.newFalse()
			b.global("collections", "OrderedDict")
			b.emptyTuple().reduce()
			b.tupleMark()
			b.reduce()
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			require.Contains(t, tensors, "w")
		})

		t.Run("MEMOIZE instead of BINPUT", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(4).emptyDict().memoize().mark()
			b.binUnicode("w").memoize()
			b.global("torch._utils", "_rebuild_tensor_v2").memoize()
			b.mark()
			b.mark()
			b.binUnicode("storage").memoize()
			b.global("torch", "FloatStorage").memoize()
			b.binUnicode("0").memoize()
			b.binUnicode("cpu").memoize()
			b.binInt1(4)
			b.tupleMark().memoize()
			b.binPersId()
			b.binInt1(0).binInt1(2).binInt1(2).tuple2().memoize()
			b.binInt1(2).binInt1(1).tuple2().memoize()
			b.newFalse()
			b.global("collections", "OrderedDict").memoize()
			b.emptyTuple().reduce().memoize()
			b.tupleMark().memoize()
			b.reduce().memoize()
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			require.Contains(t, tensors, "w")
		})

		t.Run("TUPLE1 and TUPLE3 (1-D and 3-D shapes)", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark()
			b.binUnicode("w")
			b.global("torch._utils", "_rebuild_tensor_v2")
			b.mark()
			b.mark()
			b.binUnicode("storage")
			b.global("torch", "FloatStorage")
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binInt1(24)
			b.tupleMark()
			b.binPersId()
			b.binInt1(0)
			b.mark().binInt1(2).binInt1(3).binInt1(4).tupleMark()
			b.mark().binInt1(12).binInt1(4).binInt1(1).tupleMark()
			b.newFalse()
			b.global("collections", "OrderedDict")
			b.emptyTuple().reduce()
			b.tupleMark()
			b.reduce()
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			assert.Equal(t, []int64{2, 3, 4}, tensors["w"].Shape)
			assert.Equal(t, []int64{12, 4, 1}, tensors["w"].Stride)
		})

		t.Run("BININT2 and BININT for larger dimensions", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark()
			b.binUnicode("w")
			b.global("torch._utils", "_rebuild_tensor_v2")
			b.mark()
			b.mark()
			b.binUnicode("storage")
			b.global("torch", "FloatStorage")
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binInt(400)
			b.tupleMark()
			b.binPersId()
			b.binInt1(0)
			b.binInt2(400).binInt1(1).tuple2()
			b.binInt1(1).binInt1(1).tuple2()
			b.newFalse()
			b.global("collections", "OrderedDict")
			b.emptyTuple().reduce()
			b.tupleMark()
			b.reduce()
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			assert.Equal(t, []int64{400, 1}, tensors["w"].Shape)
		})

		t.Run("LONG1 for storage_offset", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark()
			b.binUnicode("w")
			b.global("torch._utils", "_rebuild_tensor_v2")
			b.mark()
			b.mark()
			b.binUnicode("storage")
			b.global("torch", "FloatStorage")
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binInt1(4)
			b.tupleMark()
			b.binPersId()
			b.long1(0x2A)
			b.binInt1(2).binInt1(2).tuple2()
			b.binInt1(2).binInt1(1).tuple2()
			b.newFalse()
			b.global("collections", "OrderedDict")
			b.emptyTuple().reduce()
			b.tupleMark()
			b.reduce()
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			assert.Equal(t, int64(42), tensors["w"].StorageOffset)
		})

		t.Run("NEWTRUE for requires_grad", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark()
			b.binUnicode("w")
			b.global("torch._utils", "_rebuild_tensor_v2")
			b.mark()
			b.mark()
			b.binUnicode("storage")
			b.global("torch", "FloatStorage")
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binInt1(4)
			b.tupleMark()
			b.binPersId()
			b.binInt1(0)
			b.binInt1(2).binInt1(2).tuple2()
			b.binInt1(2).binInt1(1).tuple2()
			b.newTrue()
			b.global("collections", "OrderedDict")
			b.emptyTuple().reduce()
			b.tupleMark()
			b.reduce()
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			require.Contains(t, tensors, "w")
		})

		t.Run("BF16/Long/Int/Short/Char/Byte/Bool/Double storage dtypes", func(t *testing.T) {
			dtypes := []struct{ pyName, wantGo string }{
				{"BFloat16Storage", "BFloat16"},
				{"LongStorage", "Long"},
				{"IntStorage", "Int"},
				{"ShortStorage", "Short"},
				{"CharStorage", "Char"},
				{"ByteStorage", "Byte"},
				{"BoolStorage", "Bool"},
				{"DoubleStorage", "Double"},
			}
			for _, dt := range dtypes {
				t.Run(dt.pyName, func(t *testing.T) {
					b := &pickleBuilder{}
					b.proto(2).emptyDict().mark()
					b.binUnicode("w")
					b.global("torch._utils", "_rebuild_tensor_v2")
					b.mark()
					b.mark()
					b.binUnicode("storage")
					b.global("torch", dt.pyName)
					b.binUnicode("0")
					b.binUnicode("cpu")
					b.binInt1(4)
					b.tupleMark()
					b.binPersId()
					b.binInt1(0)
					b.binInt1(2).binInt1(2).tuple2()
					b.binInt1(2).binInt1(1).tuple2()
					b.newFalse()
					b.global("collections", "OrderedDict")
					b.emptyTuple().reduce()
					b.tupleMark()
					b.reduce()
					b.setItems().stop()

					tensors, err := parsePyTorchStateDict(b.bytes())
					require.NoError(t, err)
					assert.Equal(t, dt.wantGo, tensors["w"].Storage.DType)
				})
			}
		})

		t.Run("storage dtype as a bare string persistent-id element", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark()
			b.binUnicode("w")
			b.global("torch._utils", "_rebuild_tensor_v2")
			b.mark()
			b.mark()
			b.binUnicode("storage")
			b.binUnicode("Float")
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binInt1(4)
			b.tupleMark()
			b.binPersId()
			b.binInt1(0)
			b.binInt1(2).binInt1(2).tuple2()
			b.binInt1(2).binInt1(1).tuple2()
			b.newFalse()
			b.global("collections", "OrderedDict")
			b.emptyTuple().reduce()
			b.tupleMark()
			b.reduce()
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			assert.Equal(t, "Float", tensors["w"].Storage.DType)
		})

		t.Run("SETITEM (single pair) instead of SETITEMS", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict()
			b.tensorEntry("w", "0", "torch", "FloatStorage", 4, 0, 2, 2, 2, 1)
			b.setItem().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			require.Contains(t, tensors, "w")
		})

		t.Run("BUILD carries a _metadata state dict, discarded", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark()
			b.tensorEntry("w", "0", "torch", "FloatStorage", 4, 0, 2, 2, 2, 1)
			b.setItems()
			b.emptyDict().mark()
			b.binUnicode("_metadata")
			b.emptyDict().mark()
			b.binUnicode("")
			b.emptyDict().mark()
			b.binUnicode("version").binInt1(1)
			b.setItems()
			b.setItems()
			b.setItems()
			b.build()
			b.stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			require.Contains(t, tensors, "w")
		})

		t.Run("non-tensor top-level entries are skipped", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark()
			b.binUnicode("some_int").binInt1(7)
			b.tensorEntry("w", "0", "torch", "FloatStorage", 4, 0, 2, 2, 2, 1)
			b.setItems().stop()

			tensors, err := parsePyTorchStateDict(b.bytes())
			require.NoError(t, err)
			assert.Len(t, tensors, 1)
			require.Contains(t, tensors, "w")
		})
	})

	t.Run("errors", func(t *testing.T) {
		t.Run("unexpected EOF", func(t *testing.T) {
			_, err := parsePyTorchStateDict([]byte{0x80, 2, '}'})
			require.Error(t, err)
		})

		t.Run("a string longer than the file reserves no memory", func(t *testing.T) {
			data := []byte{0x80, 2, 'X', 0xff, 0xff, 0xff, 0xff, 'a'}
			var err error
			res := testing.Benchmark(func(b *testing.B) {
				for range b.N {
					_, err = parsePyTorchStateDict(data)
				}
			})
			require.ErrorIs(t, err, io.ErrUnexpectedEOF)
			assert.Less(t, res.AllocedBytesPerOp(), int64(1<<20))
		})

		t.Run("unsupported opcode", func(t *testing.T) {
			_, err := parsePyTorchStateDict([]byte{0x80, 2, 0xFF, '.'})
			require.Error(t, err)
			assert.Contains(t, err.Error(), "unsupported opcode")
		})

		t.Run("BINGET of unset memo index", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).binGet(5).stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "BINGET of unset memo index")
		})

		t.Run("LONG_BINGET of unset memo index", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).longBinGet(5).stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "LONG_BINGET of unset memo index")
		})

		t.Run("STACK_GLOBAL operands not strings", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(4).binInt1(1).binInt1(2).raw(0x93).stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "STACK_GLOBAL operands not strings")
		})

		t.Run("SETITEMS with odd item count", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark().binUnicode("k").setItems().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "odd item count")
		})

		t.Run("SETITEMS target is not a dict", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).binInt1(1).mark().binUnicode("k").binInt1(1).setItems().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "SETITEMS target is not a dict")
		})

		t.Run("dict key is not a string (SETITEMS)", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark().binInt1(1).binInt1(2).setItems().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "dict key is not a string")
		})

		t.Run("SETITEM target is not a dict", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).binInt1(1).binUnicode("k").binInt1(2).setItem().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "SETITEM target is not a dict")
		})

		t.Run("dict key is not a string (SETITEM)", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().binInt1(1).binInt1(2).setItem().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "dict key is not a string")
		})

		t.Run("REDUCE args not a tuple", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).global("torch._utils", "_rebuild_tensor_v2").binInt1(1).reduce().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "REDUCE args not a tuple")
		})

		t.Run("REDUCE callable is not a global reference", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).binInt1(1).emptyTuple().reduce().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "REDUCE callable is not a global reference")
		})

		t.Run("unsupported REDUCE target", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).global("os", "system").emptyTuple().reduce().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "unsupported REDUCE target")
		})

		t.Run("_rebuild_tensor_v2 called with too few args", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).global("torch._utils", "_rebuild_tensor_v2")
			b.mark().binInt1(1).binInt1(2).tupleMark()
			b.reduce().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "want >= 4")
		})

		t.Run("_rebuild_tensor_v2's storage arg is not a resolved persistent id", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).global("torch._utils", "_rebuild_tensor_v2")
			b.mark()
			b.binInt1(0)
			b.binInt1(0).binInt1(0).tuple1()
			b.binInt1(0).tuple1()
			b.tupleMark()
			b.reduce().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "storage arg is not a resolved persistent id")
		})

		t.Run("unsupported persistent id shape", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).binInt1(1).binPersId().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "unsupported persistent id shape")
		})

		t.Run("unsupported persistent id tag", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).mark()
			b.binUnicode("not-storage")
			b.binUnicode("Float")
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binInt1(4)
			b.tupleMark()
			b.binPersId().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "unsupported persistent id tag")
		})

		t.Run("unsupported storage type tag", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).mark()
			b.binUnicode("storage")
			b.binInt1(1)
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binInt1(4)
			b.tupleMark()
			b.binPersId().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "unsupported storage type tag")
		})

		t.Run("storage key is not a string", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).mark()
			b.binUnicode("storage")
			b.global("torch", "FloatStorage")
			b.binInt1(0)
			b.binUnicode("cpu")
			b.binInt1(4)
			b.tupleMark()
			b.binPersId().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "storage key is not a string")
		})

		t.Run("storage numel not an int", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).mark()
			b.binUnicode("storage")
			b.global("torch", "FloatStorage")
			b.binUnicode("0")
			b.binUnicode("cpu")
			b.binUnicode("not-a-number")
			b.tupleMark()
			b.binPersId().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "storage numel")
		})

		t.Run("OrderedDict initializer entry is not a pair", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).global("collections", "OrderedDict")
			b.mark()
			b.mark().binInt1(1).tupleMark()
			b.tupleMark()
			b.reduce().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "OrderedDict initializer entry is not a")
		})

		t.Run("OrderedDict initializer key is not a string", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).global("collections", "OrderedDict")
			b.mark()
			b.mark()
			b.binInt1(1).binInt1(2).tuple2()
			b.tupleMark()
			b.tupleMark()
			b.reduce().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "OrderedDict initializer key is not a string")
		})

		t.Run("top-level object is not a dict", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).binInt1(1).stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "top-level object is not a dict")
		})

		t.Run("no tensors found in state_dict", func(t *testing.T) {
			b := &pickleBuilder{}
			b.proto(2).emptyDict().mark().binUnicode("k").binInt1(1).setItems().stop()
			_, err := parsePyTorchStateDict(b.bytes())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "no tensors found")
		})
	})

	t.Run("truncated at every point", func(t *testing.T) {
		full := singleTensorStateDict("w")
		for n := 1; n < len(full); n++ {
			_, err := parsePyTorchStateDict(full[:n])
			assert.Error(t, err, "truncated stream of length %d (out of %d)", n, len(full))
		}
	})

	t.Run("truncated opcode variants", func(t *testing.T) {
		b := &pickleBuilder{}
		b.proto(4)
		b.longBinPut(0)
		b.longBinGet(0)
		b.stackGlobal("collections", "OrderedDict")
		b.shortBinUnicode("x")
		b.memoize()
		b.binInt2(1000)
		b.binInt(100000)
		b.long1(0x01, 0x02, 0x03)
		b.stop()
		full := b.bytes()
		for n := 1; n < len(full); n++ {
			_, err := parsePyTorchStateDict(full[:n])
			assert.Error(t, err, "truncated stream of length %d (out of %d)", n, len(full))
		}
	})

	t.Run("an opcode without its operands on the stack is an error", func(t *testing.T) {
		one := []byte{'K', 1}
		for name, c := range map[string]struct {
			op    []byte
			needs int // operands the opcode takes from the stack
		}{
			"BINPUT": {[]byte{'q', 0}, 1}, "LONG_BINPUT": {[]byte{'r', 0, 0, 0, 0}, 1}, "MEMOIZE": {[]byte{0x94}, 1},
			"STACK_GLOBAL": {[]byte{0x93}, 2}, "TUPLE1": {[]byte{0x85}, 1}, "TUPLE2": {[]byte{0x86}, 2}, "TUPLE3": {[]byte{0x87}, 3},
			"BINPERSID": {[]byte{'Q'}, 1}, "REDUCE": {[]byte{'R'}, 2}, "SETITEM": {[]byte{'s'}, 3}, "BUILD": {[]byte{'b'}, 2}, "STOP": {[]byte{'.'}, 1},
			"SETITEMS": {[]byte{'(', 'u'}, 1},
		} {
			for have := 0; have < c.needs; have++ {
				_, err := parsePyTorchStateDict(append(bytes.Repeat(one, have), c.op...))
				assert.ErrorContains(t, err, "empty stack", "%s with %d of %d operands", name, have, c.needs)
			}
		}
		for _, op := range []byte{'t', 'u'} {
			_, err := parsePyTorchStateDict([]byte{'K', 1, op})
			assert.ErrorContains(t, err, "no MARK", "opcode %q", op)
		}
	})

	t.Run("an opcode cut off within its argument is an error", func(t *testing.T) {
		for name, data := range map[string]string{
			"PROTO": "\x80", "BINUNICODE length": "X\x01\x00", "BINUNICODE text": "X\x02\x00\x00\x00a", "SHORT_BINUNICODE length": "\x8c", "SHORT_BINUNICODE text": "\x8c\x02a",
			"BINPUT": "}q", "LONG_BINPUT": "}r\x00", "BINGET": "h", "LONG_BINGET": "j\x00", "GLOBAL module": "ctorch", "GLOBAL name": "ctorch\nFloat",
			"BININT1": "K", "BININT2": "M\x01", "BININT": "J\x01\x02", "LONG1 length": "\x8a", "LONG1 payload": "\x8a\x02\x01",
		} {
			_, err := parsePyTorchStateDict([]byte(data))
			require.Error(t, err, name)
			assert.True(t, errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF), "%s: %v", name, err)
		}
	})
}

func TestDecodeLong1(t *testing.T) {
	tests := []struct {
		name string
		in   []byte
		want int64
	}{
		{"empty", []byte{}, 0},
		{"single positive byte", []byte{0x2A}, 42},
		{"single negative byte (two's complement)", []byte{0xFF}, -1},
		{"two bytes positive", []byte{0x00, 0x01}, 256},
		{"two bytes negative", []byte{0xFF, 0xFF}, -1},
		{"three bytes positive", []byte{0x01, 0x00, 0x00}, 1},
		{"zero", []byte{0x00}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, decodeLong1(tt.in))
		})
	}
}

func TestStorageDType(t *testing.T) {
	assert.Equal(t, "Float", storageDType("FloatStorage"))
	assert.Equal(t, "BFloat16", storageDType("BFloat16Storage"))
	assert.Equal(t, "Storage", storageDType("Storage"))
	assert.Equal(t, "Weird", storageDType("Weird"))
}

func Test_resolvePersistentID(t *testing.T) {
	good := func(dtype any) []any {
		return []any{"storage", dtype, "7", "cpu", int64(12)}
	}
	t.Run("global dtype", func(t *testing.T) {
		ref, err := resolvePersistentID(good(pyGlobal{Module: "torch", Name: "HalfStorage"}))
		require.NoError(t, err)
		assert.Equal(t, ptStorageRef{DType: "Half", Key: "7", NumElems: 12}, ref)
	})
	t.Run("string dtype", func(t *testing.T) {
		ref, err := resolvePersistentID(good("Long"))
		require.NoError(t, err)
		assert.Equal(t, "Long", ref.DType)
	})
	t.Run("not a tuple", func(t *testing.T) {
		_, err := resolvePersistentID("nope")
		assert.ErrorContains(t, err, "unsupported persistent id shape")
	})
	t.Run("tuple too short", func(t *testing.T) {
		_, err := resolvePersistentID([]any{"storage", "Float"})
		assert.ErrorContains(t, err, "unsupported persistent id shape")
	})
	t.Run("wrong tag", func(t *testing.T) {
		pid := good("Float")
		pid[0] = "other"
		_, err := resolvePersistentID(pid)
		assert.ErrorContains(t, err, "unsupported persistent id tag")
	})
	t.Run("non-string tag", func(t *testing.T) {
		pid := good("Float")
		pid[0] = int64(1)
		_, err := resolvePersistentID(pid)
		assert.ErrorContains(t, err, "unsupported persistent id tag")
	})
	t.Run("bad dtype type", func(t *testing.T) {
		_, err := resolvePersistentID(good(int64(3)))
		assert.ErrorContains(t, err, "unsupported storage type tag")
	})
	t.Run("key not a string", func(t *testing.T) {
		pid := good("Float")
		pid[2] = int64(0)
		_, err := resolvePersistentID(pid)
		assert.ErrorContains(t, err, "storage key is not a string")
	})
	t.Run("numel not an int", func(t *testing.T) {
		pid := good("Float")
		pid[4] = "x"
		_, err := resolvePersistentID(pid)
		assert.ErrorContains(t, err, "storage numel")
	})
}

func Test_applyReduce(t *testing.T) {
	ref := ptStorageRef{DType: "Float", Key: "0", NumElems: 4}
	rebuild := pyGlobal{Module: "torch._utils", Name: "_rebuild_tensor_v2"}
	args := func() []any {
		return []any{ref, int64(1), []any{int64(2), int64(2)}, []any{int64(2), int64(1)}, false}
	}
	t.Run("rebuild_tensor_v2", func(t *testing.T) {
		got, err := applyReduce(rebuild, args())
		require.NoError(t, err)
		tn, ok := got.(*ptTensor)
		require.True(t, ok)
		assert.Equal(t, ref, tn.Storage)
		assert.Equal(t, int64(1), tn.StorageOffset)
		assert.Equal(t, []int64{2, 2}, tn.Shape)
		assert.Equal(t, []int64{2, 1}, tn.Stride)
	})
	t.Run("legacy rebuild_tensor with 4 args", func(t *testing.T) {
		got, err := applyReduce(pyGlobal{Module: "torch._utils", Name: "_rebuild_tensor"}, args()[:4])
		require.NoError(t, err)
		assert.IsType(t, &ptTensor{}, got)
	})
	t.Run("too few args", func(t *testing.T) {
		_, err := applyReduce(rebuild, args()[:3])
		assert.ErrorContains(t, err, "want >= 4")
	})
	t.Run("storage arg unresolved", func(t *testing.T) {
		a := args()
		a[0] = "x"
		_, err := applyReduce(rebuild, a)
		assert.ErrorContains(t, err, "storage arg")
	})
	t.Run("bad offset", func(t *testing.T) {
		a := args()
		a[1] = "x"
		_, err := applyReduce(rebuild, a)
		assert.ErrorContains(t, err, "storage_offset")
	})
	t.Run("bad size", func(t *testing.T) {
		a := args()
		a[2] = int64(1)
		_, err := applyReduce(rebuild, a)
		assert.ErrorContains(t, err, "size")
	})
	t.Run("bad stride", func(t *testing.T) {
		a := args()
		a[3] = int64(1)
		_, err := applyReduce(rebuild, a)
		assert.ErrorContains(t, err, "stride")
	})
	od := pyGlobal{Module: "collections", Name: "OrderedDict"}
	t.Run("OrderedDict without args", func(t *testing.T) {
		got, err := applyReduce(od, nil)
		require.NoError(t, err)
		assert.Equal(t, map[string]any{}, got)
	})
	t.Run("OrderedDict with pairs", func(t *testing.T) {
		got, err := applyReduce(od, []any{[]any{[]any{"a", int64(1)}, []any{"b", int64(2)}}})
		require.NoError(t, err)
		assert.Equal(t, map[string]any{"a": int64(1), "b": int64(2)}, got)
	})
	t.Run("OrderedDict non-tuple initializer is ignored", func(t *testing.T) {
		got, err := applyReduce(od, []any{int64(5)})
		require.NoError(t, err)
		assert.Equal(t, map[string]any{}, got)
	})
	t.Run("OrderedDict entry not a pair", func(t *testing.T) {
		_, err := applyReduce(od, []any{[]any{[]any{"a"}}})
		assert.ErrorContains(t, err, "not a (k,v) pair")
	})
	t.Run("OrderedDict key not a string", func(t *testing.T) {
		_, err := applyReduce(od, []any{[]any{[]any{int64(1), int64(2)}}})
		assert.ErrorContains(t, err, "key is not a string")
	})
	t.Run("callable not a global", func(t *testing.T) {
		_, err := applyReduce("x", nil)
		assert.ErrorContains(t, err, "not a global reference")
	})
	t.Run("unsupported target", func(t *testing.T) {
		_, err := applyReduce(pyGlobal{Module: "os", Name: "system"}, nil)
		assert.ErrorContains(t, err, "unsupported REDUCE target os.system")
	})
}

func Test_toInt64(t *testing.T) {
	t.Run("int64", func(t *testing.T) {
		v, err := toInt64(int64(-5))
		require.NoError(t, err)
		assert.Equal(t, int64(-5), v)
	})
	t.Run("other types error", func(t *testing.T) {
		for _, in := range []any{"x", 1, 1.5, nil, true} {
			_, err := toInt64(in)
			assert.ErrorContains(t, err, "expected int", "%T", in)
		}
	})
}

func Test_toInt64Slice(t *testing.T) {
	t.Run("tuple of ints", func(t *testing.T) {
		v, err := toInt64Slice([]any{int64(1), int64(2)})
		require.NoError(t, err)
		assert.Equal(t, []int64{1, 2}, v)
	})
	t.Run("empty tuple", func(t *testing.T) {
		v, err := toInt64Slice([]any{})
		require.NoError(t, err)
		assert.Empty(t, v)
	})
	t.Run("not a tuple", func(t *testing.T) {
		_, err := toInt64Slice(int64(1))
		assert.ErrorContains(t, err, "expected tuple")
	})
	t.Run("non-int element", func(t *testing.T) {
		_, err := toInt64Slice([]any{int64(1), "x"})
		assert.ErrorContains(t, err, "expected int")
	})
}

func Test_normalizeStateDict(t *testing.T) {
	t.Run("sets names and skips non-tensors", func(t *testing.T) {
		tn := &ptTensor{Shape: []int64{1}}
		out, err := normalizeStateDict(map[string]any{"w": tn, "n": int64(3)})
		require.NoError(t, err)
		require.Len(t, out, 1)
		assert.Equal(t, "w", out["w"].Name)
	})
	t.Run("not a dict", func(t *testing.T) {
		_, err := normalizeStateDict([]any{})
		assert.ErrorContains(t, err, "not a dict")
	})
	t.Run("no tensors", func(t *testing.T) {
		_, err := normalizeStateDict(map[string]any{"n": int64(3)})
		assert.ErrorContains(t, err, "no tensors found")
	})
}
